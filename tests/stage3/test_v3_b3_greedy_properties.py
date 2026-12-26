"""Stage 3 tests for greedy B3 under the overlap rule (V3.A6, Req 8.3, 8.5, 8.7).

Greedy B3 is ``engine.methods.b3_flow.match``. It visits Eligible_Edges from the
cheapest to the most expensive (ties by Player id, then Game id) and takes a pair
when the Game is below U_j and the Player holds neither that Game nor a Game that
overlaps it (decision D1).

This file checks three things on greedy B3:

* **Hand instances (Req 8.3, 8.5).** Two small Instances worked out by hand. One
  gives a Player two non-overlapping Games plus a cheaper Game that overlaps one
  of them. The other gives two overlapping Games with capacity 1 each.
* **Seeded property (Req 8.5, 8.7).** For each fixed seed in a small range, a
  generated Instance must have no Player holding two overlapping Games, no Game
  above U_j, and an identical Raw_Assignment on a second run.

The hand instances use geometry that differs from ``test_v3_baseline_multigame.py``:
a partial overlap instead of touching endpoints, and capacity interacting with
overlap. The seeded generator is a ``random.Random`` loop rather than Hypothesis,
so every instance is reproducible from its seed alone.

Greedy B3 has no Lⱼ requirement and makes no optimality claim, so these tests
check feasibility and determinism, not an objective value.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import pytest

from engine.methods.b3_flow import match as greedy_match
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc

# Shared base instant (whole seconds, aware UTC). Hand instances use it directly.
_BASE = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_MINUTE = timedelta(minutes=1)

# Seeds for the property test. Small on purpose: each instance is solved in
# milliseconds, and a fixed range keeps the suite deterministic.
_SEEDS = range(30)


def _config(seed: int = 0) -> Config:
    """alpha = 1 so Edge_Cost is d / r (monotone in distance), tau = 0.5."""
    return Config(radius_mi=100.0, tau=0.5, alpha=1.0, beta=0.0, gamma=0.0, seed=seed)


def _player(pid: str, lon: float = 0.0) -> Player:
    """A Player at the equator, available 18:00-22:00 UTC."""
    return Player(
        id=pid,
        lat=0.0,
        lon=lon,
        avail_start=_BASE,
        avail_end=_BASE + timedelta(hours=4),
    )


def _game(
    gid: str,
    lon: float,
    start: datetime,
    end: datetime,
    *,
    min_players: int = 1,
    max_players: int = 5,
) -> Game:
    """A Game at the equator with the given interval and roster bounds."""
    return Game(
        id=gid,
        lat=0.0,
        lon=lon,
        start=start,
        end=end,
        min_players=min_players,
        max_players=max_players,
    )


def _games_held(raw, pid: str) -> set[str]:
    """Game ids that ``pid`` holds in the Raw_Assignment."""
    return {gid for p, gid in raw if p == pid}


# ---------------------------------------------------------------------------
# Hand instances
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.3", "8.5")
def test_v3_b3_hand_player_takes_both_non_overlapping_games_and_skips_overlapping_cheap_one():
    """A Player holds two non-overlapping Games and skips the overlapping cheapest one.

    ``gMid`` (18:30-19:30) sits at the Player's longitude, so it is the cheapest edge
    (cost 0). Greedy takes it first. ``gEarly`` (18:00-19:00) overlaps ``gMid`` and
    is skipped. ``gLate`` (20:00-21:00) does not overlap ``gMid`` (they are separated
    by 30 minutes), so greedy takes it. The Player ends with ``{gMid, gLate}``.
    """
    players = (_player("p1"),)
    games = (
        _game("gMid", 0.0, _BASE + 30 * _MINUTE, _BASE + 90 * _MINUTE),
        _game("gEarly", 0.1, _BASE, _BASE + 60 * _MINUTE),
        _game("gLate", 0.1, _BASE + 120 * _MINUTE, _BASE + 180 * _MINUTE),
    )
    inst = Instance(players=players, games=games, config=_config())

    result = greedy_match(inst.players, inst.games, inst.config)

    assert _games_held(result.raw, "p1") == {"gMid", "gLate"}
    assert result.evaluation.feasible is True
    assert result.evaluation.violations["overlap"] == 0


@pytest.mark.criteria("8.3", "8.5")
def test_v3_b3_hand_partial_overlap_and_capacity_one_each_game():
    """Overlapping Games with capacity 1 each: the overlap rule and U_j both bind.

    ``gX`` (18:00-20:00) and ``gY`` (19:00-21:00) partially overlap, and each has
    U = 1. Both Players are at the same spot, so every edge costs the same for
    ``gX`` (cost 0). Greedy processes ``(0, p1, gX)`` and ``(0, p2, gX)`` first:
    ``p1`` fills ``gX`` and ``p2`` is blocked by capacity. Next ``(c, p1, gY)``
    is blocked by the overlap with ``gX``, and ``(c, p2, gY)`` takes ``gY``.
    The result is ``{(p1, gX), (p2, gY)}``: one Game per Player, and no Game over U_j.
    """
    players = (_player("p1"), _player("p2"))
    games = (
        _game("gX", 0.0, _BASE, _BASE + 120 * _MINUTE, max_players=1),
        _game("gY", 0.05, _BASE + 60 * _MINUTE, _BASE + 180 * _MINUTE, max_players=1),
    )
    inst = Instance(players=players, games=games, config=_config())

    result = greedy_match(inst.players, inst.games, inst.config)

    assert set(result.raw) == {("p1", "gX"), ("p2", "gY")}
    assert result.evaluation.feasible is True
    assert result.evaluation.violations == {
        "ineligible": 0,
        "over_capacity": 0,
        "overlap": 0,
        "duplicate": 0,
    }


# ---------------------------------------------------------------------------
# Seeded property: overlap, capacity, determinism (Req 8.3, 8.5, 8.7)
# ---------------------------------------------------------------------------
def _seeded_instance(seed: int) -> Instance:
    """A reproducible Instance built from ``random.Random(seed)``.

    Players and Games sit in a small box around the origin, so distances fall
    partly inside and partly outside the radius. Game windows fall in a 6-hour
    span and last 30 to 180 minutes, so overlaps happen often. Capacities and
    minimum rosters are drawn from 1 to 4 with ``1 <= L <= U``.
    """
    rng = random.Random(seed)
    n_players = rng.randint(2, 8)
    n_games = rng.randint(1, 5)

    players = []
    for i in range(n_players):
        start_min = rng.randrange(0, 60)
        end_min = rng.randrange(200, 300)
        players.append(
            Player(
                id=f"p{i}",
                lat=rng.uniform(-0.3, 0.3),
                lon=rng.uniform(-0.3, 0.3),
                avail_start=_BASE + start_min * _MINUTE,
                avail_end=_BASE + end_min * _MINUTE,
            )
        )

    games = []
    for j in range(n_games):
        start_min = rng.randrange(0, 180)
        duration_min = rng.randrange(30, 181)
        hi = rng.randint(1, 4)
        lo = rng.randint(1, hi)
        games.append(
            Game(
                id=f"g{j}",
                lat=rng.uniform(-0.3, 0.3),
                lon=rng.uniform(-0.3, 0.3),
                start=_BASE + start_min * _MINUTE,
                end=_BASE + (start_min + duration_min) * _MINUTE,
                min_players=lo,
                max_players=hi,
            )
        )

    config = Config(
        radius_mi=rng.uniform(15.0, 60.0),
        tau=0.5,
        alpha=rng.random(),
        beta=0.0,
        gamma=0.0,
        seed=seed,
    )
    return Instance(players=tuple(players), games=tuple(games), config=config)


@pytest.mark.criteria("8.3", "8.5", "8.7")
@pytest.mark.parametrize("seed", _SEEDS)
def test_v3_b3_seeded_overlap_capacity_and_determinism(seed: int) -> None:
    """On a seeded Instance, greedy B3 never over-fills a Game, never gives a Player
    two overlapping Games, and returns the same Raw_Assignment on a second run.
    """
    inst = _seeded_instance(seed)
    windows = {g.id: (g.start, g.end) for g in inst.games}
    capacity = {g.id: g.max_players for g in inst.games}

    first = greedy_match(inst.players, inst.games, inst.config)

    # No Player holds two overlapping Games (overlap rule, decision D1).
    games_by_player: dict[str, list[str]] = {}
    for pid, gid in first.raw:
        games_by_player.setdefault(pid, []).append(gid)
    for pid, held in games_by_player.items():
        for a in range(len(held)):
            for b in range(a + 1, len(held)):
                sa, ea = windows[held[a]]
                sb, eb = windows[held[b]]
                assert not (max(sa, sb) < min(ea, eb)), (
                    f"seed {seed}: Player {pid!r} holds overlapping Games "
                    f"{held[a]!r} and {held[b]!r}"
                )

    # No Game exceeds U_j (Req 8.5).
    counts: dict[str, int] = {}
    for _pid, gid in first.raw:
        counts[gid] = counts.get(gid, 0) + 1
    for gid, n in counts.items():
        assert n <= capacity[gid], (
            f"seed {seed}: Game {gid!r} holds {n} Players, above U_j={capacity[gid]}"
        )

    # Determinism: a second run on the same Instance and Config is identical (Req 8.7).
    second = greedy_match(inst.players, inst.games, inst.config)
    assert second.raw == first.raw, f"seed {seed}: second run differs from the first"
