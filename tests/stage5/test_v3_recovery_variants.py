"""Stage 5 tests for the cancellation-step variants of Proposed_Dynamic (V3.A17, D29).

Three variants share the Proposed_Dynamic handler, its arrival routine, and its
pending set. Only the candidate choice of the cancellation recovery differs:

* NER: case (a) candidates only (no overlapping Game), smallest Haversine
  distance d(p, j) first, ties by player id.
* GR: case (a) candidates only, smallest Edge_Cost c(p, j) first, ties by player id.
* BLR: the Algorithm 2 candidates (cases (a) and (b)), top ten by score. Every
  change set of one or two distinct candidates is tested. A set is feasible when
  it brings n_j to L_j (without exceeding U_j) and keeps every touched donor at
  n_k >= L_k with all of its moves counted together. The best feasible set has
  the fewest changes, then the largest sum of scores, then the smallest sorted
  player ids. The set is applied whole. If none is feasible, nothing changes and
  the Game joins the pending set.

Hand instances use explicit edges (every c = 0, real Haversine d) where only the
distance or the score order matters. Computed-graph instances (explicit_edges
unset) are used where Edge_Cost must differ from d (alpha = 0 gives c = 1 - T).
Every scenario runs the invariant checker (Req 11.14) and the Evaluator, which
must report zero Constraint_Violations (Req 11.7).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine import get_method
from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.events import Event
from engine.methods.dynamic_base import DynamicState, check_dynamic_invariants
from engine.methods.proposed_dynamic import (
    BLR_MAX_CHANGES,
    BLR_TOP,
    _blr_change_sets,
    ablation_from_method_id,
    make_dynamic_handler,
    make_proposed_handler,
)
from engine.model import Config, Game, Instance, Player
from engine.timeutil import to_engine_time

UTC = timezone.utc

_A_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_A_END = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)
_H1_END = datetime(2024, 6, 1, 19, 0, 0, tzinfo=UTC)
_KICKOFF_S = to_engine_time(_A_START, "g", "start")
# Event time 17:00, one hour before every kickoff used here.
_T0 = _KICKOFF_S - 3600


def _cfg(gamma: float = 1.0, alpha: float = 0.5, ablation=frozenset()) -> Config:
    return Config(
        radius_mi=100.0,
        tau=0.1,
        alpha=alpha,
        beta=1.0,
        gamma=gamma,
        seed=0,
        ablation=frozenset(ablation),
    )


def _player(pid: str, lon: float = 0.0, end: datetime = _A_END) -> Player:
    """A Player on the equator at ``lon``; availability covers the game window by default."""
    return Player(id=pid, lat=0.0, lon=lon, avail_start=_A_START, avail_end=end)


def _game(gid: str, lo: int, hi: int, lon: float = 0.0) -> Game:
    """A Game on the equator at ``lon`` with window 18:00-20:00 (kickoff 18:00)."""
    return Game(
        id=gid, lat=0.0, lon=lon, start=_A_START, end=_A_END,
        min_players=lo, max_players=hi,
    )


def _state(players, games, assignment, *, edges=None, cfg=None, arrivals=None) -> DynamicState:
    """Build a DynamicState; ``edges`` selects explicit edges, else geometry builds them."""
    inst = Instance(
        players=tuple(players),
        games=tuple(games),
        config=cfg or _cfg(),
        explicit_edges=None if edges is None else frozenset(edges),
    )
    return DynamicState(
        instance=inst,
        graph=build_graph(inst),
        assignment=set(assignment),
        arrival_s=dict(arrivals or {}),
    )


def _handler(method_id: str, gamma: float = 1.0):
    return make_dynamic_handler(method_id, _cfg(gamma=gamma))


def _cancel(pid: str, t: int = _T0) -> Event:
    return Event(time_s=t, kind="cancel", entity_id=pid)


def _pids(cands) -> list[str]:
    return [pid for _score, pid, _donor in cands]


def _assert_clean(state: DynamicState, event: Event, rec) -> None:
    """Invariant checker (Req 11.14) and Evaluator (Req 11.7) report no violations."""
    check_dynamic_invariants(state, event.time_s, rec.added)
    result = evaluate(state.instance, state.graph, sorted(state.assignment))
    assert result.violations == {
        "ineligible": 0,
        "over_capacity": 0,
        "overlap": 0,
        "duplicate": 0,
    }
    assert result.feasible is True


# ---------------------------------------------------------------------------
# Registration and ablation mechanism (Req 1.6, 11.9)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.6", "11.9")
def test_variant_ids_map_to_flags_resolve_and_select_their_rule():
    """Each variant id maps to its flag, resolves to the Proposed_Dynamic match, and sets its rule."""
    assert ablation_from_method_id("Proposed-NER") == "ner"
    assert ablation_from_method_id("Proposed-GR") == "gr"
    assert ablation_from_method_id("Proposed-BLR") == "blr"
    assert ablation_from_method_id("Proposed") is None

    match = get_method("Proposed-NER")
    assert get_method("Proposed-GR") is match
    assert get_method("Proposed-BLR") is match

    assert _handler("Proposed-NER").rule == "ner"
    assert _handler("Proposed-GR").rule == "gr"
    assert _handler("Proposed-BLR").rule == "blr"
    assert _handler("Proposed").rule == "proposed"
    assert _handler("Proposed-no_recovery").rule == "proposed"

    # A static-ablation suffix is still rejected by the dynamic mechanism.
    with pytest.raises(ValueError):
        ablation_from_method_id("Proposed-no_distance")


@pytest.mark.criteria("11.9")
def test_two_variant_flags_at_once_are_rejected():
    """At most one variant flag may be set on a handler."""
    with pytest.raises(ValueError):
        make_proposed_handler(_cfg(ablation={"ner", "blr"}))


# ---------------------------------------------------------------------------
# NER: case (a) only, smallest d(p, j), ties by player id (explicit edges)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.4")
def test_ner_joins_nearest_case_a_candidate_where_proposed_takes_smallest_id():
    """NER picks the nearer Player; the Algorithm 2 rule with equal scores picks the smaller id.

    gB (L = 2, U = 3) holds {p2, p4}; p4 cancels. pz (1.4 mi from gB) and pa
    (3.5 mi) both hold no Game, so both are case (a). With gamma = 0 and c = 0
    their Algorithm 2 scores tie, so Proposed takes "pa" by id. NER takes "pz".
    """
    players = [_player("p2"), _player("p4"), _player("pa", 0.05), _player("pz", 0.02)]
    gB = _game("gB", 2, 3)
    edges = {("p2", "gB"), ("p4", "gB"), ("pa", "gB"), ("pz", "gB")}
    assignment = {("p2", "gB"), ("p4", "gB")}

    st = _state(players, [gB], assignment, edges=edges, cfg=_cfg(gamma=0.0))
    ner = _handler("Proposed-NER", gamma=0.0)
    assert _pids(ner._candidates(st, "gB", "p4", _T0)) == ["pz", "pa"]
    assert ner._edge_distance(st, "pz", "gB") < ner._edge_distance(st, "pa", "gB")

    event = _cancel("p4")
    rec = ner.handle(st, event)
    assert rec.accepted is True
    assert rec.added == frozenset({("pz", "gB")})
    assert rec.removed == frozenset({("p4", "gB")})
    assert rec.recovered_at_s == _T0
    _assert_clean(st, event, rec)

    st2 = _state(players, [gB], assignment, edges=edges, cfg=_cfg(gamma=0.0))
    prop = _handler("Proposed", gamma=0.0)
    rec2 = prop.handle(st2, event)
    assert rec2.added == frozenset({("pa", "gB")})


@pytest.mark.criteria("11.3", "11.4")
def test_ner_ignores_nearer_case_b_candidate():
    """A nearer Player who holds an overlapping Game is not an NER candidate.

    pb (0.8 mi from gB) holds gK, which overlaps gB. gK has n_k = 3 and L_k = 2,
    so pb would pass the donor rule. NER considers only case (a), so it takes pf (3.5 mi).
    Proposed, with gamma = 0, lists pf (score 1) before pb (score 0).
    """
    players = [
        _player("p2"), _player("p4"), _player("pb", 0.01),
        _player("pf", 0.05), _player("pk1"), _player("pk2"),
    ]
    gB = _game("gB", 2, 3)
    gK = _game("gK", 2, 3)
    edges = {
        ("p2", "gB"), ("p4", "gB"), ("pb", "gB"), ("pf", "gB"),
        ("pb", "gK"), ("pk1", "gK"), ("pk2", "gK"),
    }
    assignment = {
        ("p2", "gB"), ("p4", "gB"), ("pb", "gK"), ("pk1", "gK"), ("pk2", "gK"),
    }

    st = _state(players, [gB, gK], assignment, edges=edges, cfg=_cfg(gamma=0.0))
    ner = _handler("Proposed-NER", gamma=0.0)
    assert _pids(ner._candidates(st, "gB", "p4", _T0)) == ["pf"]

    event = _cancel("p4")
    rec = ner.handle(st, event)
    assert rec.added == frozenset({("pf", "gB")})
    assert ("pb", "gK") in st.assignment
    _assert_clean(st, event, rec)

    st2 = _state(players, [gB, gK], assignment, edges=edges, cfg=_cfg(gamma=0.0))
    prop = _handler("Proposed", gamma=0.0)
    assert "pb" in _pids(prop._candidates(st2, "gB", "p4", _T0))


@pytest.mark.criteria("11.3", "11.4")
def test_ner_breaks_equal_distance_ties_by_player_id():
    """Two Players at the same distance from gB are ordered by ascending player id."""
    players = [_player("p2"), _player("p4"), _player("pd", 0.02), _player("pc", 0.02)]
    gB = _game("gB", 2, 3)
    edges = {("p2", "gB"), ("p4", "gB"), ("pd", "gB"), ("pc", "gB")}
    assignment = {("p2", "gB"), ("p4", "gB")}

    st = _state(players, [gB], assignment, edges=edges)
    ner = _handler("Proposed-NER")
    assert _pids(ner._candidates(st, "gB", "p4", _T0)) == ["pc", "pd"]

    event = _cancel("p4")
    rec = ner.handle(st, event)
    assert rec.added == frozenset({("pc", "gB")})
    _assert_clean(st, event, rec)


@pytest.mark.criteria("11.4", "11.11")
def test_ner_keeps_partial_recovery_and_marks_game_pending():
    """With one case (a) candidate for a two-player gap, NER keeps that move and marks gB pending.

    gB (L = 4, U = 5) holds {p2, p4, p6}. After p4 cancels, n = 2 and two more
    are needed. Only pc is a candidate, so the partial result (n = 3) is kept and
    gB joins the pending set (Req 11.11).
    """
    players = [_player("p2"), _player("p4"), _player("p6"), _player("pc", 0.02)]
    gB = _game("gB", 4, 5)
    edges = {("p2", "gB"), ("p4", "gB"), ("p6", "gB"), ("pc", "gB")}
    assignment = {("p2", "gB"), ("p4", "gB"), ("p6", "gB")}

    st = _state(players, [gB], assignment, edges=edges)
    ner = _handler("Proposed-NER")
    event = _cancel("p4")
    rec = ner.handle(st, event)

    assert rec.added == frozenset({("pc", "gB")})
    assert rec.recovered_at_s is None
    assert rec.n_end == 3
    assert "gB" in ner.pending
    assert st.roster_size("gB") == 3
    _assert_clean(st, event, rec)


# ---------------------------------------------------------------------------
# GR: case (a) only, smallest c(p, j), ties by player id
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.4")
def test_gr_picks_lowest_edge_cost_where_ner_picks_nearest():
    """With alpha = 0 the cost c = 1 - T ignores distance, so GR and NER pick different Players.

    pz sits on gB (d = 0) but is available for half the window, so c = 0.5. pa is
    6.9 mi away but available for the whole window, so c = 0. NER takes the
    nearer pz; GR takes the cheaper pa.
    """
    players = [
        _player("p2"), _player("p4"),
        _player("pz", 0.0, end=_H1_END),
        _player("pa", 0.1),
    ]
    gB = _game("gB", 2, 3)
    assignment = {("p2", "gB"), ("p4", "gB")}
    cfg = _cfg(gamma=0.0, alpha=0.0)

    gr_state = _state(players, [gB], assignment, cfg=cfg)
    gr = _handler("Proposed-GR", gamma=0.0)
    assert gr._edge_cost(gr_state, "pa", "gB") == pytest.approx(0.0)
    assert gr._edge_cost(gr_state, "pz", "gB") == pytest.approx(0.5)
    assert _pids(gr._candidates(gr_state, "gB", "p4", _T0)) == ["pa", "pz"]
    event = _cancel("p4")
    rec = gr.handle(gr_state, event)
    assert rec.added == frozenset({("pa", "gB")})
    _assert_clean(gr_state, event, rec)

    ner_state = _state(players, [gB], assignment, cfg=cfg)
    ner = _handler("Proposed-NER", gamma=0.0)
    assert _pids(ner._candidates(ner_state, "gB", "p4", _T0)) == ["pz", "pa"]
    rec_ner = ner.handle(ner_state, event)
    assert rec_ner.added == frozenset({("pz", "gB")})


@pytest.mark.criteria("11.3", "11.4")
def test_gr_excludes_case_b_and_breaks_cost_ties_by_player_id():
    """GR ignores distance and case (b). With equal c = 0, the smaller id among case (a) wins.

    pb (lowest id) holds an overlapping Game gK, so it is case (b) and excluded.
    pa and pz are case (a), both with c = 0 on explicit edges. The tie goes to
    "pa" even though pz is nearer, which shows that distance plays no part.
    """
    players = [
        _player("p2"), _player("p4"), _player("pb"),
        _player("pz", 0.02), _player("pa", 0.05),
        _player("pk1", 0.1), _player("pk2", 0.1),
    ]
    gB = _game("gB", 2, 3)
    gK = _game("gK", 2, 3)
    edges = {
        ("p2", "gB"), ("p4", "gB"), ("pb", "gB"), ("pz", "gB"), ("pa", "gB"),
        ("pb", "gK"), ("pk1", "gK"), ("pk2", "gK"),
    }
    assignment = {
        ("p2", "gB"), ("p4", "gB"), ("pb", "gK"), ("pk1", "gK"), ("pk2", "gK"),
    }

    st = _state(players, [gB, gK], assignment, edges=edges, cfg=_cfg(gamma=0.0))
    gr = _handler("Proposed-GR", gamma=0.0)
    assert _pids(gr._candidates(st, "gB", "p4", _T0)) == ["pa", "pz"]

    event = _cancel("p4")
    rec = gr.handle(st, event)
    assert rec.added == frozenset({("pa", "gB")})
    assert ("pb", "gK") in st.assignment
    _assert_clean(st, event, rec)


# ---------------------------------------------------------------------------
# BLR: joint change sets over the top ten Algorithm 2 candidates
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.3", "11.4")
def test_blr_takes_single_best_change_and_leaves_donor_alone():
    """Among feasible sets with the fewest changes, the largest score sum wins.

    gB (L = 2, U = 3) holds {p2, p4}; p4 cancels, so one change is needed. pa is
    case (a) with score 0. pk is case (b) with score -2 and donor gK. The single
    move of pa is best. The two-change set {pa, pk} is also feasible, but it has
    more changes, so it is not chosen, and pk stays on gK.
    """
    players = [_player("p2"), _player("p4"), _player("pa"), _player("pk"),
               _player("pk1"), _player("pk2")]
    gB = _game("gB", 2, 3)
    gK = _game("gK", 2, 3)
    edges = {
        ("p2", "gB"), ("p4", "gB"), ("pa", "gB"), ("pk", "gB"),
        ("pk", "gK"), ("pk1", "gK"), ("pk2", "gK"),
    }
    assignment = {("p2", "gB"), ("p4", "gB"), ("pk", "gK"), ("pk1", "gK"), ("pk2", "gK")}

    st = _state(players, [gB, gK], assignment, edges=edges)
    blr = _handler("Proposed-BLR", gamma=1.0)
    event = _cancel("p4")
    rec = blr.handle(st, event)

    assert rec.added == frozenset({("pa", "gB")})
    assert rec.removed == frozenset({("p4", "gB")})
    assert ("pk", "gK") in st.assignment
    assert rec.recovered_at_s == _T0
    assert "gB" not in blr.pending
    _assert_clean(st, event, rec)


@pytest.mark.criteria("11.3", "11.4")
def test_blr_uses_two_changes_and_takes_the_higher_sum_when_one_cannot_reach_l():
    """When one change cannot reach L, the best feasible pair is applied as a whole.

    gB (L = 4, U = 5) holds {p2, p6, p4}; p4 cancels, so two are needed. pa and
    pb are case (a) with score 0 each. pk is case (b) with score -2. The pair
    {pa, pb} has the largest sum, so both join gB and gK keeps its three Players.
    """
    players = [
        _player("p2"), _player("p4"), _player("p6"),
        _player("pa"), _player("pb"), _player("pk"),
        _player("q1"), _player("q2"),
    ]
    gB = _game("gB", 4, 5)
    gK = _game("gK", 2, 4)
    edges = {
        ("p2", "gB"), ("p4", "gB"), ("p6", "gB"), ("pa", "gB"), ("pb", "gB"), ("pk", "gB"),
        ("pk", "gK"), ("q1", "gK"), ("q2", "gK"),
    }
    assignment = {
        ("p2", "gB"), ("p4", "gB"), ("p6", "gB"),
        ("pk", "gK"), ("q1", "gK"), ("q2", "gK"),
    }

    st = _state(players, [gB, gK], assignment, edges=edges)
    blr = _handler("Proposed-BLR", gamma=1.0)
    event = _cancel("p4")
    rec = blr.handle(st, event)

    assert rec.added == frozenset({("pa", "gB"), ("pb", "gB")})
    assert st.roster_size("gB") == 4
    assert ("pk", "gK") in st.assignment
    assert rec.recovered_at_s == _T0
    _assert_clean(st, event, rec)


@pytest.mark.criteria("11.4", "11.11")
def test_blr_joint_donor_check_rejects_two_moves_that_drop_donor_below_l():
    """Two moves from one donor are rejected together even though each passes alone.

    gK (L = 2, U = 4) holds {pk1, pk2, pk3}. Each of pk1 and pk2 alone leaves gK
    at n = 2 >= L_K, so both are candidates. Moving both leaves gK at 1, which is
    below L_K. gB (L = 4) needs two, and no feasible set exists, so no change is
    made and gB is pending. Proposed moves pk1 alone and leaves a partial change,
    which BLR must not do.
    """
    players = [
        _player("p2"), _player("p4"), _player("p6"),
        _player("pk1"), _player("pk2"), _player("pk3"),
    ]
    gB = _game("gB", 4, 5)
    gK = _game("gK", 2, 4)
    edges = {
        ("p2", "gB"), ("p4", "gB"), ("p6", "gB"), ("pk1", "gB"), ("pk2", "gB"),
        ("pk1", "gK"), ("pk2", "gK"), ("pk3", "gK"),
    }
    assignment = {
        ("p2", "gB"), ("p4", "gB"), ("p6", "gB"),
        ("pk1", "gK"), ("pk2", "gK"), ("pk3", "gK"),
    }

    st = _state(players, [gB, gK], assignment, edges=edges)
    blr = _handler("Proposed-BLR", gamma=1.0)
    assert _pids(blr._candidates(st, "gB", "p4", _T0)) == ["pk1", "pk2"]

    event = _cancel("p4")
    rec = blr.handle(st, event)
    assert rec.added == frozenset()
    assert st.roster_size("gK") == 3
    assert st.roster_size("gB") == 2
    assert "gB" in blr.pending
    _assert_clean(st, event, rec)

    st2 = _state(players, [gB, gK], assignment, edges=edges)
    prop = _handler("Proposed", gamma=1.0)
    rec2 = prop.handle(st2, event)
    assert rec2.added == frozenset({("pk1", "gB")})


@pytest.mark.criteria("11.3", "11.4")
def test_blr_pool_is_top_ten_so_the_eleventh_candidate_is_not_used():
    """Only the top ten candidates form change sets, so an eleventh cannot repair the gap.

    Geometry (computed graph, alpha = 1, so c = d / r with r = 100 mi):
    gB (L = 4, U = 5) holds {p2, p6, p4}. gK (L = 9, U = 10) holds ten Players
    pk01-pk10 on gB's point, so each has c(pk, gB) = 0 and score 1 - c(pk, gK)
    = 0.967. q is 86 mi from gB and holds nothing, so its score is 0.136, the
    eleventh candidate. Any two of pk01-pk10 together would take gK below 9, so
    the top ten yield no feasible set. Proposed reaches L by moving pk01 and then
    q, which proves q was available.
    """
    players = [_player("p2"), _player("p4"), _player("p6"), _player("q", 1.25)]
    pks = [f"pk{i:02d}" for i in range(1, 11)]
    players += [_player(pid) for pid in pks]
    gB = _game("gB", 4, 5)
    gK = _game("gK", 9, 10, lon=1.40)
    edges = {("p2", "gB"), ("p4", "gB"), ("p6", "gB"), ("q", "gB")}
    edges |= {(pid, "gB") for pid in pks}
    edges |= {(pid, "gK") for pid in pks}
    assignment = {("p2", "gB"), ("p4", "gB"), ("p6", "gB")}
    assignment |= {(pid, "gK") for pid in pks}
    cfg = _cfg(gamma=0.0, alpha=1.0)

    st = _state(players, [gB, gK], assignment, cfg=cfg)
    blr = _handler("Proposed-BLR", gamma=0.0)
    cands = blr._candidates(st, "gB", "p4", _T0)
    assert len(cands) == 11
    assert _pids(cands)[-1] == "q"

    event = _cancel("p4")
    rec = blr.handle(st, event)
    assert rec.added == frozenset()
    assert st.roster_size("gB") == 2
    assert st.roster_size("gK") == 10
    assert "gB" in blr.pending
    _assert_clean(st, event, rec)

    st2 = _state(players, [gB, gK], assignment, cfg=cfg)
    prop = _handler("Proposed", gamma=0.0)
    rec2 = prop.handle(st2, event)
    assert rec2.added == frozenset({("pk01", "gB"), ("q", "gB")})
    assert st2.roster_size("gB") == 4


@pytest.mark.criteria("11.4")
def test_blr_breaks_score_ties_by_smallest_sorted_player_ids():
    """With every score equal, the feasible pair with the smallest sorted ids is chosen.

    gamma = 0 and c = 0 give every case (a) candidate score 1, so every pair has
    sum 2. gB (L = 4) needs two of pd, pb, pa, pc. The pair ("pa", "pb") is the
    smallest sorted id tuple.
    """
    players = [
        _player("p2"), _player("p4"), _player("p6"),
        _player("pd"), _player("pb"), _player("pa"), _player("pc"),
    ]
    gB = _game("gB", 4, 5)
    edges = {("p2", "gB"), ("p4", "gB"), ("p6", "gB")}
    edges |= {(pid, "gB") for pid in ("pd", "pb", "pa", "pc")}
    assignment = {("p2", "gB"), ("p4", "gB"), ("p6", "gB")}

    st = _state(players, [gB], assignment, edges=edges, cfg=_cfg(gamma=0.0))
    blr = _handler("Proposed-BLR", gamma=0.0)
    event = _cancel("p4")
    rec = blr.handle(st, event)

    assert rec.added == frozenset({("pa", "gB"), ("pb", "gB")})
    _assert_clean(st, event, rec)


@pytest.mark.criteria("11.4", "11.11")
def test_blr_no_feasible_set_makes_no_change_and_marks_pending():
    """When no set of at most two changes reaches L, nothing changes and gB goes pending.

    gB (L = 5, U = 6) holds {p2, p6, p4}; after p4 cancels, three are needed.
    pa, pb and pc are case (a) candidates, but two changes give n = 4 < 5.
    """
    players = [
        _player("p2"), _player("p4"), _player("p6"),
        _player("pa"), _player("pb"), _player("pc"),
    ]
    gB = _game("gB", 5, 6)
    edges = {("p2", "gB"), ("p4", "gB"), ("p6", "gB"), ("pa", "gB"), ("pb", "gB"), ("pc", "gB")}
    assignment = {("p2", "gB"), ("p4", "gB"), ("p6", "gB")}

    st = _state(players, [gB], assignment, edges=edges)
    blr = _handler("Proposed-BLR", gamma=1.0)
    event = _cancel("p4")
    rec = blr.handle(st, event)

    assert rec.added == frozenset()
    assert rec.n_end == 2
    assert st.assignment == {("p2", "gB"), ("p6", "gB")}
    assert "gB" in blr.pending
    _assert_clean(st, event, rec)


@pytest.mark.criteria("11.4")
def test_blr_change_sets_are_one_or_two_distinct_candidates_over_top_ten():
    """The frozen BLR parameters are K = 2 and top ten, and each set has 1 or 2 distinct indices."""
    assert BLR_TOP == 10
    assert BLR_MAX_CHANGES == 2

    sets = list(_blr_change_sets(BLR_TOP))
    assert len(sets) == 10 + 45
    assert len(set(sets)) == len(sets)
    for members in sets:
        assert 1 <= len(members) <= 2
        assert len(set(members)) == len(members)


# ---------------------------------------------------------------------------
# Same stream, same records; zero violations; donors never dropped below L (Req 11.7, 11.13)
# ---------------------------------------------------------------------------
def _stream_run(method_id: str):
    """Run one fixed event stream on a computed-graph instance with fresh state.

    Games gA (L = 3, U = 4) and gB (L = 2, U = 3) overlap. Cancellations and two
    arrivals alternate, so recovery, donor moves, pending, and arrival fills all
    run. Returns (records, final sorted assignment, Evaluator result).
    """
    cfg = _cfg(gamma=1.0, alpha=0.5)
    t0 = _T0
    arrivals = {"n1": t0 + 600, "n2": t0 + 1200}
    lons = {
        "a1": 0.0, "a2": 0.01, "a3": 0.02, "x1": 0.05, "x2": 0.03,
        "b1": 0.1, "b2": 0.09, "n1": 0.04, "n2": 0.0,
    }
    players = [_player(pid, lon) for pid, lon in lons.items()]
    games = [_game("gA", 3, 4, lon=0.0), _game("gB", 2, 3, lon=0.1)]
    assignment = {
        ("a1", "gA"), ("a2", "gA"), ("a3", "gA"), ("b1", "gB"), ("b2", "gB"),
    }
    events = [
        _cancel("a1", t0),
        _cancel("b1", t0 + 300),
        Event(time_s=t0 + 600, kind="arrive_player", entity_id="n1"),
        _cancel("a2", t0 + 900),
        Event(time_s=t0 + 1200, kind="arrive_player", entity_id="n2"),
        _cancel("b2", t0 + 1500),
    ]

    st = _state(players, games, assignment, cfg=cfg, arrivals=arrivals)
    handler = make_dynamic_handler(method_id, cfg)
    lowers = {g.id: g.min_players for g in games}
    records = []
    for event in events:
        before = {gid: st.roster_size(gid) for gid in lowers}
        rec = handler.handle(st, event)
        check_dynamic_invariants(st, event.time_s, rec.added)
        # A Game that was at L or above may drop below L only as the cancelled Player's
        # own Game, and then it must be pending. A donor move never does this (Req 11.4).
        for gid, lo in lowers.items():
            if st.kickoff_s(gid) <= event.time_s:
                continue
            if before[gid] >= lo and st.roster_size(gid) < lo:
                assert gid in handler.pending, (
                    f"{method_id}: game {gid} fell below L without pending at t={event.time_s}"
                )
        records.append(rec)

    result = evaluate(st.instance, st.graph, sorted(st.assignment))
    return records, sorted(st.assignment), result


@pytest.mark.criteria("11.13")
@pytest.mark.parametrize("method_id", ["Proposed", "Proposed-NER", "Proposed-GR", "Proposed-BLR"])
def test_same_event_stream_gives_identical_records_twice(method_id):
    """Two fresh runs of the same event stream produce identical records and assignments."""
    records_a, assignment_a, _ = _stream_run(method_id)
    records_b, assignment_b, _ = _stream_run(method_id)
    assert records_a == records_b
    assert assignment_a == assignment_b


@pytest.mark.criteria("11.7")
@pytest.mark.parametrize("method_id", ["Proposed", "Proposed-NER", "Proposed-GR", "Proposed-BLR"])
def test_stream_has_zero_constraint_violations(method_id):
    """After every event the invariants hold, and the final assignment has zero violations."""
    records, _assignment, result = _stream_run(method_id)
    assert len(records) == 6
    assert result.violations == {
        "ineligible": 0,
        "over_capacity": 0,
        "overlap": 0,
        "duplicate": 0,
    }
    assert result.feasible is True


# ---------------------------------------------------------------------------
# Arrivals use the Proposed rule under every variant (V3.A17)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("11.5", "11.11")
@pytest.mark.parametrize("method_id", ["Proposed-BLR", "Proposed-NER"])
def test_arrival_below_l_matches_proposed_under_variant(method_id):
    """A free arriving Player fills a below-L Game exactly as Proposed does.

    gB (L = 2, U = 2) holds {p2}, so one more Player is needed and there is no
    open slot for the fill step. pa arrives at t and is 3.5 mi from gB; pb is
    already present, 1.4 mi from gB. With gamma = 1 and c = 0, Proposed orders
    the candidates by id and adds "pa". NER would order by distance and add "pb",
    so the test separates the two rules.
    """
    players = [_player("p2"), _player("pb", 0.02), _player("pa", 0.05)]
    gB = _game("gB", 2, 2)
    edges = {("p2", "gB"), ("pb", "gB"), ("pa", "gB")}
    assignment = {("p2", "gB")}
    arrivals = {"pa": _T0}
    event = Event(time_s=_T0, kind="arrive_player", entity_id="pa")

    prop_state = _state(players, [gB], assignment, edges=edges, arrivals=arrivals)
    prop_rec = _handler("Proposed").handle(prop_state, event)

    var_state = _state(players, [gB], assignment, edges=edges, arrivals=arrivals)
    var_rec = _handler(method_id).handle(var_state, event)

    assert prop_rec.added == frozenset({("pa", "gB")})
    assert var_rec.added == prop_rec.added
    assert var_rec.removed == prop_rec.removed
    assert var_state.assignment == prop_state.assignment
    _assert_clean(var_state, event, var_rec)


@pytest.mark.criteria("11.5")
def test_blr_arrival_on_empty_roster_forms_game_at_l():
    """An arrival on an empty roster forms a Game with L = 3 under BLR.

    gB (L = 3, U = 4) has no Players. Four Players have edges to it, and pa is
    the arriving Player. BLR's cancellation search can add at most two Players
    per call, so BLR can reach L = 3 on arrival only through the Proposed fill.
    The result must match Proposed: pa, pb and pc reach L, and the fill adds pd.
    """
    players = [_player("pa"), _player("pb", 0.01), _player("pc", 0.02), _player("pd", 0.03)]
    gB = _game("gB", 3, 4)
    edges = {(pid, "gB") for pid in ("pa", "pb", "pc", "pd")}
    arrivals = {"pa": _T0}
    event = Event(time_s=_T0, kind="arrive_player", entity_id="pa")

    blr_state = _state(players, [gB], set(), edges=edges, arrivals=arrivals)
    blr_rec = _handler("Proposed-BLR").handle(blr_state, event)

    prop_state = _state(players, [gB], set(), edges=edges, arrivals=arrivals)
    prop_rec = _handler("Proposed").handle(prop_state, event)

    assert blr_state.roster_size("gB") >= 3
    assert ("pa", "gB") in blr_rec.added
    assert blr_rec.added == prop_rec.added
    assert blr_state.assignment == prop_state.assignment
    _assert_clean(blr_state, event, blr_rec)
