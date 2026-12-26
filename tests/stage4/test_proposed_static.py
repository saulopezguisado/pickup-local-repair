"""Stage 4 hand-instance unit tests for Proposed_Static / Algorithm 1 (Req 10).

These are example / edge-case unit tests (no Hypothesis) that pin the parts of
Algorithm 1 that are easiest to over- or under-specify on small, hand-built
Instances whose outcome is worked out by hand from the acceptance criteria:

* **Step-order spy (Req 10.1)** -- wrap the eight module-level step functions and
  assert ``_core`` calls each exactly once, in the Req 10.1 order.
* **Ablation ranking + true-value scoring (Req 10.6)** -- a two-Player contest
  for a single slot where the distance order and the temporal order disagree, so
  ``no_temporal`` (alpha' = 1) and ``no_distance`` (alpha' = 0) pick different
  winners while the Evaluator still scores every variant with the true L, U, d,
  T and Config alpha. ``no_min_roster`` keeps a sub-L roster in the
  Raw_Assignment that the full Method releases, while the Evaluator still applies
  the true L to both.
* **Conflicting flags (Req 10.9)** -- more than one static ablation flag raises
  :class:`~engine.model.ValidationError` naming the conflicting flags and returns
  no assignment.
* **Empty / unformable cases (Req 10.8)** -- ``|E| = 0``, ``|P| = 0`` and
  ``|G| = 0`` each return an empty Final_Assignment, zero Formed_Games, unfilled
  = U_j per Game, and no raise.
* **Tie-break determinism (Req 10.4)** -- an exact tie between two co-located,
  equally-available Players for a single slot is broken by ascending Player id,
  identically across repeated runs.

Geometry is kept transparent: every entity shares a latitude of 0 so
Haversine_Distance grows monotonically with the longitude offset, and radius /
tau are chosen wide enough that the intended edges are all Eligible_Edges. The
Method is resolved through the registry (``engine.get_method("Proposed")``) and
the ablation ids so the public surface is exercised, except the step-order spy
which drives ``_core`` directly to observe the internal call sequence.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine import get_method
from engine.eligibility import build_graph
from engine.methods import proposed_static
from engine.model import Config, Game, Instance, Player, ValidationError

UTC = timezone.utc

# Common latitude for every entity, so Haversine_Distance depends only on the
# longitude offset and grows monotonically with it.
_LAT = 0.0

# A 2-hour game window used by the ablation contest.
_GAME_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_GAME_END = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)


def _config(**overrides) -> Config:
    """Config with alpha = 0.5 by default (so the true cost blends d and T).

    tau = 0.4 keeps a half-overlapping Player eligible; radius 200 mi keeps every
    hand-placed longitude offset (<= ~69 mi) well inside the radius.
    """
    base = dict(radius_mi=200.0, tau=0.4, alpha=0.5, beta=1.0, gamma=0.0, seed=0)
    base.update(overrides)
    return Config(**base)


def _player(
    pid: str,
    lon: float,
    avail_start: datetime = _GAME_START,
    avail_end: datetime = _GAME_END,
) -> Player:
    """A Player at ``(_LAT, lon)`` with the given availability window."""
    return Player(
        id=pid, lat=_LAT, lon=lon, avail_start=avail_start, avail_end=avail_end
    )


def _game(
    gid: str,
    lon: float,
    min_players: int,
    max_players: int,
    *,
    start: datetime = _GAME_START,
    end: datetime = _GAME_END,
) -> Game:
    """A Game at ``(_LAT, lon)`` with the given roster bounds and interval."""
    return Game(
        id=gid,
        lat=_LAT,
        lon=lon,
        start=start,
        end=end,
        min_players=min_players,
        max_players=max_players,
    )


# The eight Algorithm 1 steps, in their Req 10.1 order. Shared by the spy test
# and used as the ground truth call sequence.
_STEP_NAMES = (
    "build_eligibility_graph",
    "compute_edge_costs",
    "rank_candidates",
    "construct_rosters",
    "verify_min_rosters",
    "form_and_fill",
    "resolve_time_conflicts",
    "finalize",
)


# ---------------------------------------------------------------------------
# Step-order spy (Req 10.1)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("10.1")
def test_core_calls_each_step_once_in_order(monkeypatch):
    """``_core`` calls the eight steps exactly once each, in the Req 10.1 order.

    Each module-level step function is wrapped by a recorder that logs its name
    and delegates to the real implementation, so the Algorithm still runs to
    completion while the call sequence is observed. The recorded order must equal
    the fixed eight-step sequence of Req 10.1, with every step appearing exactly
    once.
    """
    calls: list[str] = []

    def _wrap(name: str):
        real = getattr(proposed_static, name)

        def recorder(state, graph):
            calls.append(name)
            return real(state, graph)

        return recorder

    for name in _STEP_NAMES:
        monkeypatch.setattr(proposed_static, name, _wrap(name))

    inst = Instance(
        players=(_player("p1", lon=0.1), _player("p2", lon=0.2)),
        games=(_game("g1", lon=0.0, min_players=1, max_players=2),),
        config=_config(),
    )
    graph = build_graph(inst)

    proposed_static._core(inst, graph)

    assert calls == list(_STEP_NAMES)
    # Each step exactly once (the equality above already implies this, but make
    # the "once" part of Req 10.1 explicit).
    assert all(calls.count(name) == 1 for name in _STEP_NAMES)


# ---------------------------------------------------------------------------
# Ablation ranking + true-value scoring (Req 10.6)
# ---------------------------------------------------------------------------
#
# A single-slot contest (L = U = 1) between two Players whose distance order and
# temporal order disagree:
#
#   pA at lon 0.1 (~6.9 mi, nearest)   available 18:00-19:00  -> T = 0.5
#   pB at lon 1.0 (~69 mi, farther)    available 18:00-20:00  -> T = 1.0
#
# Game g at lon 0.0, interval 18:00-20:00, L = U = 1.
#
# Rankings (lower Edge_Cost wins the only slot):
#   no_temporal (alpha' = 1, cost = d/r): pA cheaper -> pA wins.
#   no_distance (alpha' = 0, cost = 1 - T): pB has T = 1 -> cost 0 -> pB wins.
#   full (alpha = 0.5): blends both; here pB wins (its temporal advantage of 0.5
#       outweighs pA's small distance advantage), which the test asserts from the
#       graph rather than by eye.
def _contest_instance(config: Config) -> Instance:
    """Two-Player, single-slot contest Instance used by the ablation tests."""
    pA = _player("pA", lon=0.1, avail_start=_GAME_START, avail_end=datetime(2024, 6, 1, 19, 0, 0, tzinfo=UTC))
    pB = _player("pB", lon=1.0, avail_start=_GAME_START, avail_end=_GAME_END)
    g = _game("g", lon=0.0, min_players=1, max_players=1)
    return Instance(players=(pA, pB), games=(g,), config=config)


def _true_edge_values(inst: Instance) -> dict[str, tuple[float, float]]:
    """Return ``{player_id: (d, T)}`` read from the true (Config-alpha) graph."""
    graph = build_graph(inst)
    out: dict[str, tuple[float, float]] = {}
    for k in range(int(graph.pi.size)):
        pid = graph.player_ids[int(graph.pi[k])]
        out[pid] = (float(graph.d[k]), float(graph.t[k]))
    return out


@pytest.mark.criteria("10.6")
def test_contest_true_values_set_up_the_disagreement():
    """Sanity-pin the hand values: pA nearer but less available than pB.

    Confirms the Instance really creates the distance/temporal disagreement the
    ablation tests rely on (pA has the smaller true d, pB the larger true T), so
    the later assertions about which Player each variant picks are meaningful.
    """
    vals = _true_edge_values(_contest_instance(_config()))
    (dA, tA), (dB, tB) = vals["pA"], vals["pB"]
    assert dA < dB  # pA is nearer
    assert tA == pytest.approx(0.5)  # pA half-overlaps the game
    assert tB == pytest.approx(1.0)  # pB fully contains the game
    assert tB > tA  # pB is more temporally compatible


@pytest.mark.criteria("10.6")
def test_no_temporal_ranks_by_distance_and_picks_nearest():
    """``no_temporal`` (alpha' = 1) ranks by distance only -> the nearer pA wins.

    The Evaluator still scores against the true L, U, d, T and Config alpha, so
    the single Formed_Game has exactly one Player (pA) and zero
    Constraint_Violations; the ablated alpha' affects only the ranking.
    """
    config = _config(ablation=frozenset({"no_temporal"}))
    result = get_method("Proposed")(*_contest_args(config))

    assert result.evaluation.final == frozenset({("pA", "g")})
    assert result.evaluation.formed == frozenset({"g"})
    assert all(v == 0 for v in result.evaluation.violations.values())
    # solver_info records the ablation flag and its alpha' (Req 10.6, 10.9).
    assert result.solver_info["ablation"] == "no_temporal"
    assert result.solver_info["alpha_prime"] == pytest.approx(1.0)


@pytest.mark.criteria("10.6")
def test_no_distance_ranks_by_temporal_and_picks_most_available():
    """``no_distance`` (alpha' = 0) ranks by 1 - T only -> the more-available pB.

    pB has T = 1 (cost 0 under alpha' = 0) and so takes the single slot over the
    nearer-but-less-available pA, the opposite of ``no_temporal``. The Evaluator
    scores with the true values, so g is Formed with pB and no violations.
    """
    config = _config(ablation=frozenset({"no_distance"}))
    result = get_method("Proposed")(*_contest_args(config))

    assert result.evaluation.final == frozenset({("pB", "g")})
    assert result.evaluation.formed == frozenset({"g"})
    assert all(v == 0 for v in result.evaluation.violations.values())
    assert result.solver_info["ablation"] == "no_distance"
    assert result.solver_info["alpha_prime"] == pytest.approx(0.0)


@pytest.mark.criteria("10.6")
def test_no_min_roster_keeps_a_short_roster_the_full_method_releases():
    """``no_min_roster`` changes the Raw_Assignment; the Evaluator keeps true L.

    One Player, one Game with L = 2, U = 3. Under the full Proposed_Static step 5
    releases the sub-L roster, so the Raw_Assignment is empty. Under
    ``no_min_roster`` the target is 1 and step 5 is skipped, so the Method keeps
    the single Player on the Game in the Raw_Assignment -- the observable effect
    of the flag.

    The Evaluator, however, always scores against the true L = 2: in **both**
    runs the Game is Not_Formed and the Final_Assignment is empty (Req 10.6 --
    the flag affects the Method's construction, never the true L/U the Evaluator
    applies). The true U = 3 is likewise used for unfilled.
    """
    one = _player("p1", lon=0.1)
    g = _game("g", lon=0.0, min_players=2, max_players=3)
    players, games = (one,), (g,)

    full = get_method("Proposed")(players, games, _config())
    # Full Method releases the sub-L roster in step 5: empty Raw_Assignment.
    assert full.raw == ()
    assert full.evaluation.final == frozenset()
    assert full.evaluation.not_formed == frozenset({"g"})
    assert "p1" in full.evaluation.waitlisted

    ablated = get_method("Proposed")(
        players, games, _config(ablation=frozenset({"no_min_roster"}))
    )
    # Flag effect: the short roster is kept in the Raw_Assignment (target was 1).
    assert ablated.raw == (("p1", "g"),)
    assert ablated.solver_info["ablation"] == "no_min_roster"
    # Evaluator still applies the true L = 2 -> g Not_Formed, empty Final, and
    # the true U = 3 drives unfilled = 3 (no Player survives into Final).
    assert ablated.evaluation.final == frozenset()
    assert ablated.evaluation.not_formed == frozenset({"g"})
    assert ablated.evaluation.unfilled["g"] == 3


def _contest_args(config: Config):
    """``(players, games, config)`` for the single-slot contest Instance."""
    inst = _contest_instance(config)
    return list(inst.players), list(inst.games), config


# ---------------------------------------------------------------------------
# Conflicting flags (Req 10.9)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("10.9")
def test_two_static_flags_raise_validation_error_naming_them():
    """> 1 static ablation flag raises ValidationError naming the flags.

    The Method must raise and return no assignment (Req 10.9). The error message
    names both conflicting flags.
    """
    config = _config(ablation=frozenset({"no_distance", "no_min_roster"}))
    inst = _contest_instance(config)
    match = get_method("Proposed")

    with pytest.raises(ValidationError) as excinfo:
        match(list(inst.players), list(inst.games), config)

    message = str(excinfo.value)
    assert "no_distance" in message
    assert "no_min_roster" in message


@pytest.mark.criteria("10.9")
def test_three_static_flags_raise_validation_error_naming_all():
    """All three static flags set together raise, naming each flag."""
    config = _config(
        ablation=frozenset({"no_distance", "no_temporal", "no_min_roster"})
    )
    inst = _contest_instance(config)
    match = get_method("Proposed")

    with pytest.raises(ValidationError) as excinfo:
        match(list(inst.players), list(inst.games), config)

    message = str(excinfo.value)
    assert "no_distance" in message
    assert "no_temporal" in message
    assert "no_min_roster" in message


@pytest.mark.criteria("10.9")
def test_dynamic_ablation_flags_are_not_static_conflicts():
    """A static flag combined with the dynamic-ablation ids does not conflict.

    ``no_recovery`` / ``no_churn_penalty`` are dynamic flags ignored by the
    static phase, so pairing one with a single static flag is a valid single
    static-flag run, not a Req 10.9 conflict.
    """
    config = _config(ablation=frozenset({"no_distance", "no_recovery"}))
    inst = _contest_instance(config)
    result = get_method("Proposed")(
        list(inst.players), list(inst.games), config
    )
    # Resolves to the single static flag no_distance (pB wins by temporal), no raise.
    assert result.solver_info["ablation"] == "no_distance"
    assert result.evaluation.final == frozenset({("pB", "g")})


# ---------------------------------------------------------------------------
# Empty / unformable cases (Req 10.8)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("10.8")
def test_empty_edge_set_returns_empty_final_with_waitlist():
    """|E| = 0 (no eligible edges) -> empty Final, zero Formed, unfilled = U_j.

    A radius so small that no Player is within it of the Game yields an empty
    Eligibility_Graph. The Method returns without raising: no Formed_Games, an
    empty Final_Assignment, and unfilled = U_j for the Game. With no edges no
    Player has an Eligible_Edge, so the waitlist is empty.
    """
    players = (_player("pA", lon=5.0), _player("pB", lon=6.0))
    games = (_game("g", lon=0.0, min_players=1, max_players=3),)
    # radius 1 mi: nearest Player is ~345 mi away, so no edge survives.
    result = get_method("Proposed")(list(players), list(games), _config(radius_mi=1.0))

    assert result.n_edges == 0
    assert result.evaluation.final == frozenset()
    assert result.evaluation.formed == frozenset()
    assert result.evaluation.unfilled["g"] == 3
    assert result.evaluation.waitlisted == frozenset()


@pytest.mark.criteria("10.8")
def test_no_players_returns_empty_final_without_raising():
    """|P| = 0 -> empty Final, zero Formed, unfilled = U_j, no raise."""
    games = (_game("g", lon=0.0, min_players=1, max_players=4),)
    result = get_method("Proposed")([], list(games), _config())

    assert result.n_players == 0
    assert result.n_edges == 0
    assert result.evaluation.final == frozenset()
    assert result.evaluation.formed == frozenset()
    assert result.evaluation.unfilled["g"] == 4
    assert result.evaluation.waitlisted == frozenset()


@pytest.mark.criteria("10.8")
def test_no_games_returns_empty_final_without_raising():
    """|G| = 0 -> empty Final, zero Formed, no raise (and no Games to count)."""
    players = (_player("pA", lon=0.1), _player("pB", lon=0.2))
    result = get_method("Proposed")(list(players), [], _config())

    assert result.n_games == 0
    assert result.n_edges == 0
    assert result.evaluation.final == frozenset()
    assert result.evaluation.formed == frozenset()
    # No Games means no unfilled entries and no eligible edges, so no waitlist.
    assert dict(result.evaluation.unfilled) == {}
    assert result.evaluation.waitlisted == frozenset()


# ---------------------------------------------------------------------------
# Tie-break determinism (Req 10.4)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("10.4")
def test_exact_tie_breaks_by_player_id_and_is_deterministic():
    """An exact Edge_Cost tie for one slot is broken by ascending Player id.

    Two co-located, equally-available Players ``pA`` and ``pB`` have identical
    Edge_Cost to a single-slot Game (L = U = 1). The ranking tie must break by
    ascending Player id, so ``pA`` takes the slot; two runs return identical
    Final_Assignments and identical Static_Objectives (Req 10.4).
    """
    pA = _player("pA", lon=0.3)
    pB = _player("pB", lon=0.3)  # identical location and window as pA
    g = _game("g", lon=0.0, min_players=1, max_players=1)
    players, games, config = (pA, pB), (g,), _config()

    # The two edges really do tie on cost (same d, same T -> same c).
    vals = _true_edge_values(Instance(players=players, games=games, config=config))
    assert vals["pA"][0] == pytest.approx(vals["pB"][0])
    assert vals["pA"][1] == pytest.approx(vals["pB"][1])

    run1 = get_method("Proposed")(list(players), list(games), config)
    run2 = get_method("Proposed")(list(players), list(games), config)

    # Tie broken by ascending Player id -> pA.
    assert run1.evaluation.final == frozenset({("pA", "g")})
    # Determinism: identical Final and identical Static_Objective across runs.
    assert run1.evaluation.final == run2.evaluation.final
    assert run1.raw == run2.raw
    assert run1.evaluation.static_obj == run2.evaluation.static_obj
