# Feature: s2-research-engine, Property 27: Churn is non-increasing in γ (exact)
"""Property test: churn is non-increasing in γ at the exact optimum (Req 11.8).

**Property 27: Churn is non-increasing in γ (exact).**

For any Small_Instance, a fixed prior assignment ``x⁰``, and any two churn
weights ``γ₁ < γ₂`` for which B5's dynamic solve
(:func:`engine.methods.b5_exact.solve_dynamic`) is **exact** at both γ, the
total assignment change ``Σ zᵢⱼ = |Final △ x⁰|`` of the Exact_Solver's
Dynamic_Objective solution is **non-increasing** in γ: ``Σz(γ₂) ≤ Σz(γ₁)``
(Req 11.8, metamorphic property; design Property 27).

Rationale: the lexicographic Dynamic_Objective fixes the Formed_Game count at
its maximum in stage 1, then maximizes ``Σ q·x − g·Σ z`` with ``g = round(γ·S)``
in stage 2 (B5 ``solve_dynamic``, Req 9.8). A larger γ raises the per-change
penalty ``g``, so an exact optimizer never *increases* the number of changed
(player, game) pairs relative to ``x⁰`` — otherwise the smaller-γ optimum would
have been strictly better at the larger γ too, contradicting optimality. The
primary Formed_Game count is identical across γ (γ lives only in the secondary
level), so comparing Σz across the two exact solves is well defined.

Setup per example (kept tiny so CP-SAT is fast and usually OPTIMAL):

- A valid geometry-based Instance with **≤ 12 Players and ≤ 4 Games** and tiny
  capacities, drawn so the Eligibility_Graph has a mix of edges.
- A valid prior ``x⁰`` taken from B5's **static** Final_Assignment on the same
  Instance (every pair is a Formed_Game pair, hence an Eligible_Edge, so
  ``solve_dynamic`` accepts it). The static solve must be exact, else discard.
- Two churn weights ``γ₁ < γ₂``; two Configs identical except for ``gamma``.
- A single cancellation event: the cancelling Player (if any) is the first
  Player holding a pair in ``x⁰``; it is passed to the Evaluator so the Churn
  it reports excludes that Player (Glossary), while Σz — the quantity Property
  27 constrains — counts every changed pair.

Only pairs where **both** dynamic solves are marked ``exact`` (Req 9.4) are
compared; if either is non-exact or failed the example is discarded with
:func:`hypothesis.assume` (``HealthCheck.filter_too_much`` suppressed).

**Validates: Requirements 11.8**

Runs under the registered Hypothesis ``solver`` profile (``max_examples=20``,
``derandomize=True``), loaded via ``settings.get_profile("solver")`` so this
Exact_Solver-based property executes the required ≥ 20 examples with a short,
reproducible CP-SAT budget (Req 19.2).
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.methods.b5_exact import solve_dynamic, solve_static
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc

# A short, few-day whole-second epoch span so player windows and game intervals
# frequently overlap (exercising temporal eligibility) while staying away from
# the datetime bounds.
_DAY = 86_400
_MIN_EPOCH = 1_700_000_000  # 2023-11-14T22:13:20Z
_MAX_EPOCH = _MIN_EPOCH + 2 * _DAY

_lat = st.floats(min_value=-60.0, max_value=60.0, allow_nan=False, allow_infinity=False)
_lon = st.floats(min_value=-120.0, max_value=120.0, allow_nan=False, allow_infinity=False)


def _whole_second_utc(sec: int) -> datetime:
    """Aware UTC datetime with zero microseconds from an epoch second (Req 1.10)."""
    return datetime.fromtimestamp(sec, tz=UTC)


@st.composite
def _window(draw: st.DrawFn) -> tuple[datetime, datetime]:
    """A (start, end) pair of whole-second aware UTC datetimes with start < end."""
    start_sec = draw(st.integers(min_value=_MIN_EPOCH, max_value=_MAX_EPOCH - 1))
    max_dur = min(_DAY, _MAX_EPOCH - start_sec)
    dur = draw(st.integers(min_value=1, max_value=max_dur))
    return _whole_second_utc(start_sec), _whole_second_utc(start_sec + dur)


@st.composite
def _player(draw: st.DrawFn, pid: str) -> Player:
    start, end = draw(_window())
    return Player(id=pid, lat=draw(_lat), lon=draw(_lon), avail_start=start, avail_end=end)


@st.composite
def _game(draw: st.DrawFn, gid: str) -> Game:
    start, end = draw(_window())
    # Tiny capacities (1-4) so the min-roster L_j and capacity U_j constraints
    # bind and CP-SAT stays small/fast. 1 <= L <= U.
    hi = draw(st.integers(min_value=1, max_value=4))
    lo = draw(st.integers(min_value=1, max_value=hi))
    return Game(
        id=gid,
        lat=draw(_lat),
        lon=draw(_lon),
        start=start,
        end=end,
        min_players=lo,
        max_players=hi,
    )


@st.composite
def _gammas(draw: st.DrawFn) -> tuple[float, float]:
    """Two churn weights γ₁ < γ₂, both finite and >= 0 (Config domain, Req 2.3)."""
    g1 = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    delta = draw(st.floats(min_value=0.05, max_value=2.0, allow_nan=False, allow_infinity=False))
    return g1, g1 + delta


@st.composite
def _case(draw: st.DrawFn) -> tuple[Instance, tuple[float, float]]:
    """A tiny valid Instance plus two ordered γ values (Req 9.7 size bounds)."""
    n_players = draw(st.integers(min_value=2, max_value=12))
    n_games = draw(st.integers(min_value=1, max_value=4))

    players = tuple(draw(_player(f"p{i}")) for i in range(n_players))
    games = tuple(draw(_game(f"g{j}")) for j in range(n_games))

    # Base config spread over r, tau, alpha for varied edge densities; a short
    # single-worker CP-SAT budget keeps every solve fast (gamma set per-solve).
    config = Config(
        radius_mi=draw(
            st.floats(min_value=1.0, max_value=6000.0, allow_nan=False, allow_infinity=False)
        ),
        tau=draw(st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False)),
        alpha=draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)),
        beta=0.0,
        gamma=0.0,
        seed=draw(st.integers(min_value=0, max_value=2**31 - 1)),
        cpsat_max_time_s=5.0,
        cpsat_max_deterministic_time=5.0,
        cpsat_num_workers=1,
    )
    inst = Instance(players=players, games=games, config=config)
    return inst, draw(_gammas())


def _sigma_z(final, prior) -> int:
    """Σ zᵢⱼ = number of changed (player, game) pairs between Final and x⁰.

    This is the symmetric difference the Dynamic_Objective penalizes (design
    Dynamic_Objective; mirrors the Evaluator's internal z count).
    """
    f = frozenset(tuple(p) for p in final)
    x0 = frozenset(tuple(p) for p in prior)
    return len(f.symmetric_difference(x0))


@pytest.mark.criteria("11.8")
@settings(
    settings.get_profile("solver"),
    suppress_health_check=[HealthCheck.filter_too_much, HealthCheck.too_slow],
)
@given(case=_case())
def test_churn_non_increasing_in_gamma(case: tuple[Instance, tuple[float, float]]) -> None:
    """At the exact Dynamic_Objective optimum, Σz(γ₂) ≤ Σz(γ₁) for γ₁ < γ₂."""
    inst, (gamma1, gamma2) = case
    graph = build_graph(inst)

    # --- Prior x⁰: B5's static Final_Assignment on this Instance. ---
    # Every pair is a Formed_Game pair (an Eligible_Edge), so solve_dynamic
    # accepts it as a valid prior (Req 9.11). Require the static solve exact.
    static_raw, static_info = solve_static(inst, graph)
    assume(static_info.get("label") == "exact")
    static_eval = evaluate(inst, graph, static_raw)
    x0 = sorted(static_eval.final)

    # The cancelling Player (if the prior is non-empty) is the lowest-id Player
    # holding a pair in x⁰; passed to the Evaluator so its reported Churn
    # excludes that Player (Glossary). Σz still counts every changed pair.
    cancelling_player = min((pid for pid, _gid in x0), default=None)

    # --- Two dynamic solves, identical except for γ. ---
    inst1 = dataclasses.replace(inst, config=dataclasses.replace(inst.config, gamma=gamma1))
    inst2 = dataclasses.replace(inst, config=dataclasses.replace(inst.config, gamma=gamma2))

    raw1, info1 = solve_dynamic(inst1, graph, x0)
    raw2, info2 = solve_dynamic(inst2, graph, x0)

    # Property 27 only compares pairs where BOTH dynamic solves are exact
    # (Req 9.4, 11.8); otherwise discard (design "property tests").
    assume(info1.get("label") == "exact")
    assume(info2.get("label") == "exact")

    # Score each dynamic result through the Evaluator with prior=x⁰ so the
    # Dynamic_Objective, Churn, and feasibility come from the single source of
    # truth (Req 5.9). An exact B5 result must be feasible (Req 9.6-style guard).
    eval1 = evaluate(inst1, graph, raw1, prior=x0, cancelling_player=cancelling_player)
    eval2 = evaluate(inst2, graph, raw2, prior=x0, cancelling_player=cancelling_player)
    assert eval1.feasible, f"B5 dynamic (γ₁) exact but infeasible: {dict(eval1.violations)}"
    assert eval2.feasible, f"B5 dynamic (γ₂) exact but infeasible: {dict(eval2.violations)}"

    # The primary Formed_Game count is γ-independent (γ lives in the secondary
    # level only), so the two exact optima are compared at the same primary.
    assert eval1.static_obj[0] == eval2.static_obj[0], (
        "Formed_Game count changed with γ, which the Dynamic_Objective forbids: "
        f"γ₁={gamma1!r} formed={eval1.static_obj[0]}, "
        f"γ₂={gamma2!r} formed={eval2.static_obj[0]}"
    )

    sigma_z1 = _sigma_z(eval1.final, x0)
    sigma_z2 = _sigma_z(eval2.final, x0)

    # Core metamorphic assertion (Req 11.8): more churn penalty cannot increase
    # the churn of the exact optimum.
    assert sigma_z2 <= sigma_z1, (
        "Churn increased with γ at the exact optimum (violates Req 11.8): "
        f"γ₁={gamma1!r} Σz={sigma_z1}, γ₂={gamma2!r} Σz={sigma_z2}"
    )
