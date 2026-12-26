"""Stage 2 example/edge-case unit tests for the Evaluator (Req 5).

These are hand-built example tests (not property tests, so no Hypothesis) that
pin the Evaluator contract that the Req 5.5 worked example
(``test_evaluator_worked_example.py``) and the Stage 2 property tests do not
cover directly:

* **Unknown id -> error (Req 5.11).** An unknown Player id and an unknown Game
  id in the Raw_Assignment each raise a :class:`ValidationError` that names the
  offending identifier, and no result is returned.
* **Infeasible flag with counts (Req 5.12, 5.1).** When one or more
  Constraint_Violations are present, ``feasible`` is ``False`` while the four
  per-type counts and the formed / not-formed / over-capacity classification are
  still returned. One case injects all four violation types at once.
* **Mismatch flag records both values (Req 5.13).** A ``reported_obj`` that
  disagrees with the Evaluator by more than 1e-6 on either lexicographic level
  sets ``objective_mismatch`` to ``(method_value, evaluator_value)``; a value
  within tolerance leaves it ``None``.
* **Z_beta only when requested (Req 5.9).** ``weighted_obj`` is ``None`` unless
  ``weighted_variant=True``, in which case it equals ``|formed| + beta * Sum(1 -
  c)`` over the Final_Assignment.
* **Dynamic objective and Churn on a hand example (Req 5.9).** With a prior
  assignment ``x0`` the Evaluator returns the lexicographic Dynamic_Objective
  ``(|formed|, Sum(1 - c) - gamma * |z|)`` with ``z = Final triangle x0`` and the
  Churn / reassignment counts per the Glossary, excluding the cancelling Player.
* **Over-capacity game excluded from Final (Req 5.2, 5.3).** A Game with n_j >
  U_j is classified as neither formed nor not-formed, counted only under type
  (b), and none of its pairs appear in the Final_Assignment, while a second,
  within-bounds Game still forms.

Every test carries ``@pytest.mark.criteria(...)`` for the Req 19.7 coverage
check and asserts only against the public contract of
:func:`engine.evaluator.evaluate`, :class:`engine.model.Instance`, and
:func:`engine.eligibility.build_graph`.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.model import Config, Game, Instance, Player, ValidationError

UTC = timezone.utc

# Two disjoint time windows so games g1/g2 do NOT overlap, and a third window
# that overlaps g1 for the overlap-violation case.
_A0 = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_A1 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_B0 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)  # starts when A ends: no overlap
_B1 = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)
# An interval that genuinely overlaps the A window (for Overlapping_Games).
_C0 = datetime(2024, 6, 1, 19, 0, 0, tzinfo=UTC)
_C1 = datetime(2024, 6, 1, 21, 0, 0, tzinfo=UTC)

# All entities share this location so geometry-based eligibility holds whenever
# the time windows are compatible and the player is co-located.
_LAT = 40.0
_LON = -80.0
# A far-away location used to force an *ineligible* (player, game) pair.
_FAR_LAT = -40.0
_FAR_LON = 100.0


def _config(*, gamma: float = 0.0, beta: float = 1.0, alpha: float = 0.0) -> Config:
    """A valid Config.

    ``alpha = 0`` weights the Edge_Cost entirely toward distance, so co-located
    pairs have ``c = 0`` and ``1 - c = 1``; that keeps the secondary objective
    and Z_beta arithmetic exact and easy to hand-check.
    """
    return Config(
        radius_mi=10.0,
        tau=0.1,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        seed=0,
    )


def _player(
    pid: str,
    *,
    start: datetime = _A0,
    end: datetime = _A1,
    lat: float = _LAT,
    lon: float = _LON,
) -> Player:
    return Player(id=pid, lat=lat, lon=lon, avail_start=start, avail_end=end)


def _game(
    gid: str,
    *,
    start: datetime = _A0,
    end: datetime = _A1,
    L: int = 1,
    U: int = 2,
    lat: float = _LAT,
    lon: float = _LON,
) -> Game:
    return Game(
        id=gid, lat=lat, lon=lon, start=start, end=end, min_players=L, max_players=U
    )


# --------------------------------------------------------------------------- #
# Unknown id -> ValidationError naming it, no result (Req 5.11)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("5.11")
def test_unknown_player_id_raises_naming_it():
    """An unknown Player id in the Raw_Assignment raises, naming the id."""
    inst = Instance(players=(_player("p1"),), games=(_game("g1"),), config=_config())
    graph = build_graph(inst)

    with pytest.raises(ValidationError) as excinfo:
        evaluate(inst, graph, [("ghost", "g1")])

    # The failure names the unknown Player identifier (Req 5.11).
    assert any("ghost" in msg for _entity, _field, msg in excinfo.value.failures)


@pytest.mark.criteria("5.11")
def test_unknown_game_id_raises_naming_it():
    """An unknown Game id in the Raw_Assignment raises, naming the id."""
    inst = Instance(players=(_player("p1"),), games=(_game("g1"),), config=_config())
    graph = build_graph(inst)

    with pytest.raises(ValidationError) as excinfo:
        evaluate(inst, graph, [("p1", "ghost")])

    assert any("ghost" in msg for _entity, _field, msg in excinfo.value.failures)


# --------------------------------------------------------------------------- #
# Infeasible flag while still returning counts + classification (Req 5.12, 5.1)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("5.12", "5.1", "5.2")
def test_duplicate_pair_is_infeasible_with_type_d_count():
    """A duplicate (Player, Game) pair -> one type (d) violation, infeasible.

    The game still forms (one distinct Player, L = 1), so the counts and
    classification are returned alongside the infeasible flag (Req 5.12).
    """
    inst = Instance(players=(_player("p1"),), games=(_game("g1"),), config=_config())
    graph = build_graph(inst)

    result = evaluate(inst, graph, [("p1", "g1"), ("p1", "g1")])

    assert result.violations == {
        "ineligible": 0,
        "over_capacity": 0,
        "overlap": 0,
        "duplicate": 1,
    }
    assert result.feasible is False
    # Classification is still returned: one distinct Player meets L = 1.
    assert result.formed == frozenset({"g1"})
    assert result.not_formed == frozenset()
    assert result.over_capacity == frozenset()


@pytest.mark.criteria("5.12", "5.1")
def test_ineligible_pair_is_infeasible_with_type_a_count():
    """An ineligible (Player, Game) pair -> one type (a) violation, infeasible.

    The ineligible pair targets a Game that stays a Not_Formed_Game, so the
    ineligible pair is never kept in the Final_Assignment and the Edge_Cost of a
    non-edge is never looked up.
    """
    # p_far is co-located nowhere near g2, so (p_far, g2) is not an Eligible_Edge.
    p_near = _player("p1")
    p_far = _player("p_far", start=_B0, end=_B1, lat=_FAR_LAT, lon=_FAR_LON)
    # g1 forms from p_near; g2 needs L = 2 but only ever gets the one ineligible
    # pair, so it is a Not_Formed_Game and the ineligible pair is dropped.
    g1 = _game("g1", L=1, U=2)
    g2 = _game("g2", start=_B0, end=_B1, L=2, U=4)
    inst = Instance(players=(p_near, p_far), games=(g1, g2), config=_config())
    graph = build_graph(inst)
    # Confirm the premise: (p_far, g2) really is not an Eligible_Edge.
    assert graph.lookup("p_far", "g2") is None

    result = evaluate(inst, graph, [("p1", "g1"), ("p_far", "g2")])

    assert result.violations["ineligible"] == 1
    assert result.violations["over_capacity"] == 0
    assert result.violations["duplicate"] == 0
    assert result.feasible is False
    # g1 formed, g2 not formed; the ineligible pair contributes nothing to Final.
    assert result.formed == frozenset({"g1"})
    assert result.not_formed == frozenset({"g2"})
    assert result.final == frozenset({("p1", "g1")})


@pytest.mark.criteria("5.12", "5.1")
def test_overlap_violation_is_infeasible_with_type_c_count():
    """A Player holding two Overlapping_Games -> one type (c) violation.

    g1 ([18,20)) and g3 ([19,21)) overlap. p1 is time-compatible with both and
    is assigned to both, giving exactly one overlapping Game pair for p1.
    """
    p1 = _player("p1", start=_A0, end=_C1)  # available 18:00-21:00, spans both
    # g1 and g3 overlap; each gets p1 plus a filler so both can form (L = 1).
    g1 = _game("g1", start=_A0, end=_A1, L=1, U=4)
    g3 = _game("g3", start=_C0, end=_C1, L=1, U=4)
    inst = Instance(players=(p1,), games=(g1, g3), config=_config())
    graph = build_graph(inst)
    # Premise: g1 and g3 are an Overlapping_Games pair.
    assert frozenset({"g1", "g3"}) in graph.overlap_pairs

    result = evaluate(inst, graph, [("p1", "g1"), ("p1", "g3")])

    assert result.violations["overlap"] == 1
    assert result.violations["ineligible"] == 0
    assert result.violations["duplicate"] == 0
    assert result.feasible is False


@pytest.mark.criteria("5.12", "5.1", "5.2")
def test_all_four_violation_types_counted_together():
    """One Raw_Assignment carrying every Constraint_Violation type at once.

    Construction (every pair below is an Eligible_Edge except the one injected
    ineligible pair, which targets a Not_Formed_Game so it is never scored):

    * type (a): (p_far, g_nf) is not an edge; g_nf stays not formed.
    * type (b): g_over has U = 1 but two distinct Players, so n_j = 2 > U.
    * type (c): p1 holds g1 and g3, exactly one Overlapping_Games pair.
    * type (d): (p1, g1) appears twice.

    g_over is held by p2 and p3 (not p1), so p1's only two games are g1 and g3
    -- a single conflicting pair. Because the type (c) count is per Player, it
    stays at exactly one regardless of how other games overlap globally.
    """
    p1 = _player("p1", start=_A0, end=_C1)  # 18:00-21:00: compatible with g1 and g3
    p2 = _player("p2", start=_B0, end=_B1)
    p3 = _player("p3", start=_B0, end=_B1)
    p_far = _player("p_far", start=_B0, end=_B1, lat=_FAR_LAT, lon=_FAR_LON)
    g1 = _game("g1", start=_A0, end=_A1, L=1, U=4)   # window A [18,20)
    g3 = _game("g3", start=_C0, end=_C1, L=1, U=4)   # window C [19,21): overlaps g1
    g_over = _game("g_over", start=_B0, end=_B1, L=1, U=1)  # window B [20,22): no overlap
    g_nf = _game("g_nf", start=_B0, end=_B1, L=2, U=4)      # window B, stays not formed
    inst = Instance(
        players=(p1, p2, p3, p_far),
        games=(g1, g3, g_over, g_nf),
        config=_config(),
    )
    graph = build_graph(inst)
    assert graph.lookup("p_far", "g_nf") is None
    assert frozenset({"g1", "g3"}) in graph.overlap_pairs
    # The type (c) count is per Player: p1 holds only g1 and g3 (one conflicting
    # pair); p2/p3 hold only g_over, so no single Player holds two overlapping
    # games other than p1's (g1, g3) -- the overlap violation count is exactly 1.

    raw = [
        ("p1", "g1"),       # eligible
        ("p1", "g1"),       # duplicate -> type (d)
        ("p1", "g3"),       # overlaps g1 -> type (c)
        ("p2", "g_over"),   # eligible
        ("p3", "g_over"),   # eligible; now g_over has 2 distinct > U=1 -> type (b)
        ("p_far", "g_nf"),  # ineligible -> type (a); g_nf stays not formed
    ]
    result = evaluate(inst, graph, raw)

    assert result.violations == {
        "ineligible": 1,
        "over_capacity": 1,
        "overlap": 1,
        "duplicate": 1,
    }
    assert result.feasible is False
    # g_over is over capacity (counted only under type (b)); g_nf not formed.
    assert "g_over" in result.over_capacity
    assert "g_nf" in result.not_formed
    # Over-capacity and not-formed games keep no pairs in Final (Req 5.3).
    assert all(gid not in {"g_over", "g_nf"} for _pid, gid in result.final)


# --------------------------------------------------------------------------- #
# Objective-mismatch indicator records both values (Req 5.13)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("5.13")
def test_reported_objective_mismatch_records_both_values():
    """A reported objective off by > 1e-6 sets objective_mismatch to both values."""
    inst = Instance(players=(_player("p1"),), games=(_game("g1", L=1, U=2),), config=_config())
    graph = build_graph(inst)

    # Evaluator value: one formed game, secondary Sum(1 - c) = 1.0 (alpha = 0,
    # co-located -> c = 0). Report a clearly different secondary level.
    reported = (1, 0.25)
    result = evaluate(inst, graph, [("p1", "g1")], reported_obj=reported)

    assert result.objective_mismatch is not None
    method_value, evaluator_value = result.objective_mismatch
    assert method_value == reported
    assert evaluator_value == result.static_obj


@pytest.mark.criteria("5.13")
def test_reported_objective_within_tolerance_leaves_no_mismatch():
    """A reported objective within 1e-6 on both levels leaves objective_mismatch None."""
    inst = Instance(players=(_player("p1"),), games=(_game("g1", L=1, U=2),), config=_config())
    graph = build_graph(inst)

    result = evaluate(inst, graph, [("p1", "g1")])
    # Report exactly the Evaluator's own value (plus a sub-tolerance nudge).
    primary, secondary = result.static_obj
    nudged = (primary, secondary + 1e-9)
    confirmed = evaluate(inst, graph, [("p1", "g1")], reported_obj=nudged)

    assert confirmed.objective_mismatch is None


@pytest.mark.criteria("5.13")
def test_reported_objective_mismatch_on_primary_level():
    """A disagreement on the primary (Formed_Game count) level alone flags a mismatch."""
    inst = Instance(players=(_player("p1"),), games=(_game("g1", L=1, U=2),), config=_config())
    graph = build_graph(inst)

    # Correct secondary, wrong primary count.
    result = evaluate(inst, graph, [("p1", "g1")])
    wrong_primary = (5, result.static_obj[1])
    flagged = evaluate(inst, graph, [("p1", "g1")], reported_obj=wrong_primary)

    assert flagged.objective_mismatch is not None
    assert flagged.objective_mismatch[0] == wrong_primary


# --------------------------------------------------------------------------- #
# Z_beta is None unless requested (Req 5.9)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("5.9")
def test_weighted_obj_none_unless_requested():
    """weighted_obj is None by default and populated only with weighted_variant."""
    inst = Instance(
        players=(_player("p1"), _player("p2")),
        games=(_game("g1", L=1, U=4),),
        config=_config(beta=2.0),
    )
    graph = build_graph(inst)
    raw = [("p1", "g1"), ("p2", "g1")]

    default = evaluate(inst, graph, raw)
    assert default.weighted_obj is None

    weighted = evaluate(inst, graph, raw, weighted_variant=True)
    # Z_beta = |formed| + beta * Sum(1 - c) = 1 + 2.0 * 2.0 = 5.0 (two co-located
    # pairs with alpha = 0 each contribute 1 - c = 1).
    assert weighted.weighted_obj == pytest.approx(1.0 + 2.0 * 2.0)


# --------------------------------------------------------------------------- #
# Dynamic objective, Churn, and reassignments on a hand example (Req 5.9)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("5.9")
def test_dynamic_objective_churn_and_reassignments_hand_example():
    """With a prior x0, the Dynamic_Objective, Churn, and reassignments match by hand.

    Setup: one Game g1 (L = 1, U = 4), players p1..p3 all eligible, gamma = 0.5.

    * x0 = {(p1, g1), (p2, g1)}  (prior assignment)
    * Final (from raw) = {(p2, g1), (p3, g1)}  (p1 removed, p3 added)

    Then:
      z = Final triangle x0 = {(p1, g1), (p3, g1)}  -> |z| = 2
      secondary = Sum(1 - c) over Final = 2.0  (two co-located pairs, alpha = 0)
      Dynamic_Objective = (|formed| = 1, 2.0 - 0.5 * 2 = 1.0)
      Churn (players changed, excluding the cancelling player p1):
        p2 unchanged; p3 added -> churn = 1
      reassignments: p3 is an addition into a game -> reassignments = 1
    """
    players = (_player("p1"), _player("p2"), _player("p3"))
    inst = Instance(players=players, games=(_game("g1", L=1, U=4),), config=_config(gamma=0.5))
    graph = build_graph(inst)

    prior = frozenset({("p1", "g1"), ("p2", "g1")})
    raw = [("p2", "g1"), ("p3", "g1")]

    result = evaluate(inst, graph, raw, prior=prior, cancelling_player="p1")

    assert result.dynamic_obj is not None
    primary, secondary = result.dynamic_obj
    assert primary == 1
    # secondary = Sum(1 - c) - gamma * |z| = 2.0 - 0.5 * 2 = 1.0
    assert secondary == pytest.approx(1.0)
    # p1 is the cancelling player and is excluded; only p3's addition counts.
    assert result.churn == 1
    assert result.reassignments == 1


@pytest.mark.criteria("5.9")
def test_dynamic_objective_none_without_prior():
    """Without a prior assignment the dynamic objective and churn stay None."""
    inst = Instance(players=(_player("p1"),), games=(_game("g1", L=1, U=4),), config=_config(gamma=0.5))
    graph = build_graph(inst)

    result = evaluate(inst, graph, [("p1", "g1")])

    assert result.dynamic_obj is None
    assert result.churn is None
    assert result.reassignments is None


# --------------------------------------------------------------------------- #
# Over-capacity game excluded from Final; a second game still forms (Req 5.2, 5.3)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("5.2", "5.3")
def test_over_capacity_game_excluded_from_final():
    """A Game with n_j > U_j is excluded from Final; a within-bounds Game forms.

    g_over (U = 1) receives two distinct Players, so n_j = 2 > U_j: it is
    classified as neither formed nor not-formed, counted only under type (b),
    and none of its pairs appear in the Final_Assignment (Req 5.2, 5.3). g_ok
    (L = 1, U = 4) receives one eligible Player and forms normally; its pair is
    kept, and it reports U_j - n_j unfilled.

    Every pair that reaches a formed game is an Eligible_Edge, so the Edge_Cost
    of a non-edge is never looked up.
    """
    p1 = _player("p1", start=_A0, end=_A1)
    p2 = _player("p2", start=_A0, end=_A1)
    p3 = _player("p3", start=_B0, end=_B1)
    # g_over at window A (p1, p2 eligible); g_ok at window B (p3 eligible). The
    # windows do not overlap, so no overlap violations arise.
    g_over = _game("g_over", start=_A0, end=_A1, L=1, U=1)
    g_ok = _game("g_ok", start=_B0, end=_B1, L=1, U=4)
    inst = Instance(players=(p1, p2, p3), games=(g_over, g_ok), config=_config())
    graph = build_graph(inst)

    raw = [("p1", "g_over"), ("p2", "g_over"), ("p3", "g_ok")]
    result = evaluate(inst, graph, raw)

    # g_over over capacity: neither formed nor not-formed, type (b) count = 1.
    assert result.over_capacity == frozenset({"g_over"})
    assert "g_over" not in result.formed
    assert "g_over" not in result.not_formed
    assert result.violations["over_capacity"] == 1
    assert result.feasible is False
    # No pair of the over-capacity game survives into Final (Req 5.3).
    assert all(gid != "g_over" for _pid, gid in result.final)
    # The over-capacity game reports U_j unfilled on Final.
    assert result.unfilled["g_over"] == 1
    # g_ok forms normally and keeps its pair.
    assert result.formed == frozenset({"g_ok"})
    assert ("p3", "g_ok") in result.final
    assert result.unfilled["g_ok"] == 4 - 1
    # Primary objective counts only the one formed game.
    assert result.static_obj[0] == 1
