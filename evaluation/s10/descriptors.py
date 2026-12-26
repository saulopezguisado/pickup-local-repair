"""S10 instance descriptors (design "Descriptors"; R3.8, R5.14).

All values are computed outside every timed region, on the experiment instance
(initial players, the Cell's engine Config). The stream descriptors are added by
task 4 in this module.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional

import numpy as np

from engine import Instance, build_graph, haversine_mi_np

#: Radius used only to list every temporally compatible pair for Distance_Binding_Share.
#: It exceeds the 12.6-mile diagonal of the baseline bounding box.
UNBOUNDED_RADIUS_MI = 100.0


@dataclass(frozen=True)
class InstanceDescriptors:
    field_count: int
    game_pitch_set_size: int
    same_pitch_overlap_pairs: int
    eligible_edges_initial: int
    mean_eligible_players_per_game: Optional[float]  # None when there are no games
    distance_binding_share: Optional[float]  # None when no pair has T >= tau
    mean_player_nearest_pitch_mi: Optional[float]  # None when there are no players or games

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def same_pitch_overlap_pairs(games) -> int:
    """Game pairs with equal (lat, lon) whose intervals overlap in time (Glossary)."""
    by_pitch: dict[tuple[float, float], list] = {}
    for g in games:
        by_pitch.setdefault((float(g.lat), float(g.lon)), []).append(g)
    count = 0
    for group in by_pitch.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if a.start < b.end and b.start < a.end:
                    count += 1
    return count


def distance_binding_share(exp_inst: Instance) -> Optional[float]:
    """Among player-game pairs with T >= tau, the share with d > r (Glossary, R5.14)."""
    wide = Instance(
        players=exp_inst.players,
        games=exp_inst.games,
        config=dataclasses.replace(exp_inst.config, radius_mi=UNBOUNDED_RADIUS_MI),
        metadata=exp_inst.metadata,
    )
    graph = build_graph(wide)
    if graph.d.size == 0:
        return None
    return float(np.count_nonzero(graph.d > exp_inst.config.radius_mi)) / float(graph.d.size)


def mean_player_nearest_pitch_mi(exp_inst: Instance) -> Optional[float]:
    """Mean distance in miles from a player to the nearest point of the Game_Pitch_Set."""
    if not exp_inst.players or not exp_inst.games:
        return None
    pitches = sorted({(float(g.lat), float(g.lon)) for g in exp_inst.games})
    p_lat = np.array([p.lat for p in exp_inst.players], dtype=np.float64)[:, None]
    p_lon = np.array([p.lon for p in exp_inst.players], dtype=np.float64)[:, None]
    g_lat = np.array([q[0] for q in pitches], dtype=np.float64)[None, :]
    g_lon = np.array([q[1] for q in pitches], dtype=np.float64)[None, :]
    d = haversine_mi_np(p_lat, p_lon, g_lat, g_lon)
    return float(np.mean(np.min(d, axis=1)))


NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class StreamDescriptors:
    """Descriptors of the reference event stream of one Cell and seed (R6.18, R7.3, R7.4)."""

    expected_arrivals: float
    realised_arrivals: int
    realised_cancellations: int
    shock_added_cancellations: object  # int, or "not_applicable" outside a rho > 0 Cell
    reference_event_stream_sha256: str
    stream_builder: str
    stream_build_s: float

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def count_cancel_events(stream) -> int:
    """Number of cancelling players in a stream (each player has at most one cancel event)."""
    return sum(1 for e in stream.events if e.kind == "cancel")


def shock_added_cancellations(inst, params, seed: int, stream) -> object:
    """Realised cancellations minus the cancelling players of the rho = 0 stream (R7.4).

    ``not_applicable`` when ``params.correlation_rho`` is 0. The rho = 0 stream comes from the
    frozen sampler on the same instance and seed; it is never built inside a timed region.
    """
    from evaluation.s10.substitution import ORIGINAL_SAMPLER

    if float(params.correlation_rho) <= 0.0:
        return NOT_APPLICABLE
    base = ORIGINAL_SAMPLER(inst, dataclasses.replace(params, correlation_rho=0.0), int(seed))
    return count_cancel_events(stream) - count_cancel_events(base)


def stream_descriptors(cell, inst, seed: int) -> tuple["StreamDescriptors", object]:
    """Build the Cell's reference stream and describe it. Returns ``(descriptors, stream)``.

    Runs outside every timed region (design "Descriptors"). The stream is built by the Cell's
    own builder, called directly with no substitution.
    """
    from evaluation.s9.recovery_audit import event_stream_sha256
    from evaluation.s10 import arrivals

    stream, builder, build_s = arrivals.cell_stream(cell, inst, seed)
    params = cell.sim_params
    desc = StreamDescriptors(
        expected_arrivals=arrivals.expected_arrivals(inst, params),
        realised_arrivals=len(stream.arriving_players),
        realised_cancellations=count_cancel_events(stream),
        shock_added_cancellations=shock_added_cancellations(inst, params, seed, stream),
        reference_event_stream_sha256=event_stream_sha256(stream.events),
        stream_builder=builder,
        stream_build_s=float(build_s),
    )
    return desc, stream


def instance_descriptors(exp_inst: Instance, field_count: int) -> InstanceDescriptors:
    """Descriptors of one Cell instance (R3.8, R5.14). ``exp_inst`` carries the Cell's Config."""
    graph = build_graph(exp_inst)
    n_games = len(exp_inst.games)
    edges = int(graph.pi.size)
    return InstanceDescriptors(
        field_count=int(field_count),
        game_pitch_set_size=len({(float(g.lat), float(g.lon)) for g in exp_inst.games}),
        same_pitch_overlap_pairs=same_pitch_overlap_pairs(exp_inst.games),
        eligible_edges_initial=edges,
        mean_eligible_players_per_game=(edges / n_games) if n_games else None,
        distance_binding_share=distance_binding_share(exp_inst),
        mean_player_nearest_pitch_mi=mean_player_nearest_pitch_mi(exp_inst),
    )
