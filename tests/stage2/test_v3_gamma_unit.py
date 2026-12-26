"""Unit tests for the gamma term of the Evaluator's Dynamic_Objective (Req 5.9, 9.8).

The Dynamic_Objective secondary value is ``Sum(1 - c) x - gamma * Sum z``, where
``z_ij = |x_ij - x0_ij|`` over the pairs of the Final_Assignment and the prior
assignment x0. Changing gamma therefore moves the secondary value by exactly
``gamma * Sum z`` and nothing else. These tests pin that on one hand instance.

The z sum is recomputed here from the pair sets directly (not from the
Evaluator's ``churn`` or ``dynamic_obj``), so the check does not depend on the
implementation it verifies.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc

_A0 = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_A1 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_LAT = 40.0
_LON = -80.0


def _config(*, gamma: float = 0.0, beta: float = 1.0, alpha: float = 0.0) -> Config:
    """A valid Config. alpha = 0 makes co-located pairs have c = 0, so 1 - c = 1."""
    return Config(
        radius_mi=10.0,
        tau=0.1,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        seed=0,
    )


def _player(pid: str) -> Player:
    return Player(id=pid, lat=_LAT, lon=_LON, avail_start=_A0, avail_end=_A1)


def _game(gid: str) -> Game:
    return Game(
        id=gid, lat=_LAT, lon=_LON, start=_A0, end=_A1, min_players=1, max_players=4
    )


def _hand_instance(gamma: float) -> Instance:
    """Three co-located Players, one Game (L = 1, U = 4), the given gamma."""
    players = (_player("p1"), _player("p2"), _player("p3"))
    return Instance(players=players, games=(_game("g1"),), config=_config(gamma=gamma))


# Fixed prior assignment x0 and the Raw_Assignment that moves away from it.
# Final = {(p2,g1), (p3,g1)}; x0 = {(p1,g1), (p2,g1)}.
_PRIOR = frozenset({("p1", "g1"), ("p2", "g1")})
_RAW = [("p2", "g1"), ("p3", "g1")]


def _sum_z(final: frozenset, prior: frozenset) -> int:
    """Sum of z_ij = |x_ij - x0_ij| over every pair in Final or the prior."""
    universe = final | prior
    return sum(abs((pair in final) - (pair in prior)) for pair in universe)


@pytest.mark.criteria("5.9", "9.8")
@pytest.mark.parametrize("gamma", [0.5, 1.0])
def test_gamma_shifts_secondary_by_gamma_times_sum_z(gamma: float):
    """Secondary(gamma = 0) - Secondary(gamma = g) equals g * Sum z to 1e-9."""
    graph_0 = build_graph(_hand_instance(gamma=0.0))
    graph_g = build_graph(_hand_instance(gamma=gamma))

    at_zero = evaluate(_hand_instance(0.0), graph_0, _RAW, prior=_PRIOR)
    at_g = evaluate(_hand_instance(gamma), graph_g, _RAW, prior=_PRIOR)

    final = frozenset(at_zero.final)
    sum_z = _sum_z(final, _PRIOR)
    # Hand check: z = {(p1,g1), (p3,g1)}, so Sum z = 2.
    assert sum_z == 2

    secondary_zero = at_zero.dynamic_obj[1]
    secondary_g = at_g.dynamic_obj[1]
    assert secondary_zero - secondary_g == pytest.approx(gamma * sum_z, abs=1e-9)
    # Primary level (Formed_Game count) is untouched by gamma (Req 5.9).
    assert at_zero.dynamic_obj[0] == at_g.dynamic_obj[0] == 1


@pytest.mark.criteria("5.9", "9.8")
def test_gamma_zero_secondary_equals_static_quality_term():
    """At gamma = 0 the Dynamic_Objective secondary equals the static quality term.

    With gamma = 0 the churn penalty vanishes, so the secondary value is the
    pure Sum(1 - c) x over the Final_Assignment, the same value the Evaluator
    reports as the Static_Objective secondary for that Final.
    """
    inst = _hand_instance(gamma=0.0)
    graph = build_graph(inst)

    result = evaluate(inst, graph, _RAW, prior=_PRIOR)

    assert result.dynamic_obj[1] == pytest.approx(result.static_obj[1], abs=1e-9)
    assert result.dynamic_obj[1] == pytest.approx(2.0, abs=1e-9)
