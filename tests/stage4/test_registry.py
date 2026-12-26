"""Stage 4 hand-instance unit tests for the Method registry (Req 1.1, 1.4, 1.6, 1.8).

The registry (``engine.METHOD_IDS`` + ``engine.get_method``) is the single lookup
every Method is resolved through (Req 1.6). This file pins its observable
contract on tiny, hand-built Instances whose outcome is worked out from the
acceptance criteria, so these are example/edge-case unit tests (no Hypothesis).

Covered here:

* **Every id is a known Method (Req 1.6).** ``METHOD_IDS`` holds exactly the 11
  expected identifiers (B1-B5, Proposed, and the five Ablation_Variant ids), and
  an unknown id raises the registry's :class:`UnknownMethodError` (a
  ``KeyError`` subclass) that names the unknown id and lists the valid ids.
* **Identical signature (Req 1.1).** For every id whose Method module exists,
  ``get_method`` resolves to a callable whose signature is exactly
  ``match(players, games, config)`` (checked with :func:`inspect.signature`),
  and all those callables share the identical signature object. The two
  DYNAMIC-ablation ids (``Proposed-no_recovery``, ``Proposed-no_churn_penalty``)
  resolve to ``engine.methods.proposed_dynamic`` (task 19.1), whose static phase
  reuses Proposed_Static, so they are runnable with the same signature.
* **Same result type and Req 1.1 fields (Req 1.4).** Running every runnable
  Method on one shared Instance returns the same :class:`MatchResult` type, with
  every Req 1.1 field present and populated (Raw_Assignment, Final_Assignment,
  Formed_Games, Waitlisted_Players, per-Game unfilled, Constraint_Violation
  counts, Static_Objective, and a non-negative runtime).
* **UTC normalization (Req 1.8).** The same Instance expressed with timezone
  bounds at offset ``+02:00`` and with the equivalent UTC bounds yields the
  identical Final_Assignment for every runnable Method.

All eleven ids are runnable now that task 19.1 has landed: B1-B5, Proposed, and
the three static Ablation_Variant ids resolve via ``proposed_static.py`` / the
baselines / ``b5_exact.py``, and the two dynamic-ablation ids
(``Proposed-no_recovery``, ``Proposed-no_churn_penalty``) resolve to
``engine.methods.proposed_dynamic``, whose static phase reuses Proposed_Static.

Geometry convention (matching the Stage 3 tests): every entity sits on the
equator (lat 0) and shares one wide availability / game window, so
Temporal_Compatibility is always 1 and eligibility and cost are driven purely by
longitude distance. With ``alpha = 1`` the Edge_Cost is exactly ``d / r``.

Each test carries ``@pytest.mark.criteria(...)`` for the Req 19.7 coverage check.
"""

from __future__ import annotations

import inspect
from datetime import datetime, timedelta, timezone

import pytest

from engine import METHOD_IDS, MatchResult, get_method
from engine.methods.registry import UnknownMethodError

UTC = timezone.utc
PLUS_TWO = timezone(timedelta(hours=2))

# The 15 ids for the registry: the design ids, B3-repair (V3.11, repair step on
# greedy B3), and the three cancellation variants (V3.A17).
EXPECTED_METHOD_IDS = (
    "B1",
    "B2",
    "B3",
    "B3-repair",
    "B4",
    "B5",
    "Proposed",
    "Proposed-no_distance",
    "Proposed-no_temporal",
    "Proposed-no_min_roster",
    "Proposed-no_recovery",
    "Proposed-no_churn_penalty",
    "Proposed-no_arrival_repair",
    "Proposed-NER",
    "Proposed-GR",
    "Proposed-BLR",
)

# Every id is runnable now that task 19.1 (proposed_dynamic) has landed: B1-B5,
# Proposed, and the three static Ablation_Variant ids resolve to proposed_static
# / the baselines / b5_exact; the two dynamic-ablation ids resolve to
# proposed_dynamic, whose static phase reuses Proposed_Static.
RUNNABLE_METHOD_IDS = (
    "B1",
    "B2",
    "B3",
    "B3-repair",
    "B4",
    "B5",
    "Proposed",
    "Proposed-no_distance",
    "Proposed-no_temporal",
    "Proposed-no_min_roster",
    "Proposed-no_recovery",
    "Proposed-no_churn_penalty",
    "Proposed-NER",
    "Proposed-GR",
    "Proposed-BLR",
)

# The two dynamic-ablation ids, which resolve to engine.methods.proposed_dynamic
# (task 19.1). Their static phase is the full Proposed_Static algorithm.
DYNAMIC_ABLATION_METHOD_IDS = (
    "Proposed-no_recovery",
    "Proposed-no_churn_penalty",
    "Proposed-no_arrival_repair",
)

# The exact parameter names every Method's match callable must expose (Req 1.1).
EXPECTED_PARAMETERS = ("players", "games", "config")

# Fields of the result object required by Req 1.1 (design "Results"): raw holds
# the Raw_Assignment, evaluation holds the Final_Assignment, Formed_Games,
# Waitlisted_Players, per-Game unfilled, Constraint_Violation counts, and the
# Static_Objective; runtime_s is the wall-clock runtime.
EVALUATION_FIELDS = (
    "final",
    "formed",
    "waitlisted",
    "unfilled",
    "violations",
    "static_obj",
)

# One wide window shared by every entity -> Temporal_Compatibility is always 1.
_WIN_START_UTC = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_WIN_END_UTC = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)

# The same two instants expressed at offset +02:00 (20:00 and 24:00 local on the
# +02:00 clock are 18:00 and 22:00 UTC). Used by the Req 1.8 UTC-normalization
# test; Engine_Time of these equals Engine_Time of the UTC bounds above.
_WIN_START_PLUS2 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=PLUS_TWO)
_WIN_END_PLUS2 = datetime(2024, 6, 2, 0, 0, 0, tzinfo=PLUS_TWO)

_LAT = 0.0  # equator: distance depends only on the longitude difference.


def _config():
    """A Config with ``alpha = 1`` (cost = d / r) and a wide radius so every
    hand-placed Game is eligible to every co-latitude Player.

    Built via the public ``engine.Config`` so the fields and defaults track the
    data model without this test importing an Engine submodule.
    """
    from engine import Config

    return Config(
        radius_mi=100.0,
        tau=0.5,
        alpha=1.0,
        beta=1.0,
        gamma=0.0,
        seed=0,
        cpsat_max_time_s=5.0,
        cpsat_max_deterministic_time=5.0,
        cpsat_num_workers=1,
    )


def _player(pid, lon, start, end):
    """A Player at ``(_LAT, lon)`` available for ``[start, end]``."""
    from engine import Player

    return Player(id=pid, lat=_LAT, lon=lon, avail_start=start, avail_end=end)


def _game(gid, lon, min_players, max_players, start, end):
    """A Game at ``(_LAT, lon)`` with the given roster bounds and window."""
    from engine import Game

    return Game(
        id=gid,
        lat=_LAT,
        lon=lon,
        start=start,
        end=end,
        min_players=min_players,
        max_players=max_players,
    )


def _shared_instance(win_start, win_end):
    """Return ``(players, games, config)`` for a hand instance that forms a Game.

    Two Players at lon 0.0 and 0.01 and one Game ``gA`` at lon 0.0 with roster
    bounds L=2, U=2: both Players are eligible (well within the 100-mile radius),
    so every Method forms ``gA`` with both Players. The window arguments let the
    caller express the identical instants in UTC or at offset +02:00 (Req 1.8).
    """
    players = [
        _player("p1", 0.0, win_start, win_end),
        _player("p2", 0.01, win_start, win_end),
    ]
    games = [_game("gA", 0.0, 2, 2, win_start, win_end)]
    return players, games, _config()


# --------------------------------------------------------------------------- #
# Req 1.6: every id is a known Method; unknown id is rejected by name.
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("1.6")
def test_method_ids_are_exactly_the_sixteen_expected():
    """METHOD_IDS holds exactly the 16 expected ids, no extras or dups (Req 1.6; D40)."""
    assert set(METHOD_IDS) == set(EXPECTED_METHOD_IDS)
    assert len(METHOD_IDS) == len(EXPECTED_METHOD_IDS) == 16
    # No duplicate id in the public tuple.
    assert len(set(METHOD_IDS)) == len(METHOD_IDS)


@pytest.mark.criteria("1.6")
def test_unknown_method_id_raises_naming_id_and_listing_valid_ids():
    """An unknown id raises UnknownMethodError naming it and listing valid ids (Req 1.6)."""
    with pytest.raises(UnknownMethodError) as excinfo:
        get_method("not-a-method")

    # UnknownMethodError is a KeyError subclass per the design.
    assert isinstance(excinfo.value, KeyError)
    message = str(excinfo.value)
    # Names the unknown id...
    assert "not-a-method" in message
    # ...and lists every valid identifier.
    for valid_id in EXPECTED_METHOD_IDS:
        assert valid_id in message, f"valid id {valid_id!r} missing from message"


# --------------------------------------------------------------------------- #
# Req 1.1: identical match(players, games, config) signature for every id whose
# module exists; the deferred dynamic-ablation ids raise ImportError.
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("1.1")
def test_runnable_ids_resolve_to_callable_with_identical_signature():
    """Every runnable id resolves to a callable with the exact match signature (Req 1.1)."""
    signatures = {}
    for method_id in RUNNABLE_METHOD_IDS:
        match = get_method(method_id)
        assert callable(match), f"{method_id} did not resolve to a callable"

        sig = inspect.signature(match)
        params = tuple(sig.parameters)
        assert params == EXPECTED_PARAMETERS, (
            f"{method_id} signature parameters {params} != {EXPECTED_PARAMETERS}"
        )
        signatures[method_id] = sig

    # Every runnable Method shares the identical signature (same parameter names
    # and order), so they are interchangeable through the registry (Req 1.1).
    distinct = set(signatures.values())
    assert len(distinct) == 1, f"runnable methods disagree on signature: {signatures}"


@pytest.mark.criteria("1.1", "1.6")
def test_dynamic_ablation_ids_resolve_to_proposed_dynamic():
    """The dynamic-ablation ids resolve to a callable match (Req 1.1, 1.6).

    ``Proposed-no_recovery`` and ``Proposed-no_churn_penalty`` map to
    ``engine.methods.proposed_dynamic`` (task 19.1), whose public ``match``
    reuses the full Proposed_Static static phase for the time-0 match. Each
    resolves to a callable with the exact ``match(players, games, config)``
    signature, so they are interchangeable through the registry (Req 1.1).
    """
    for method_id in DYNAMIC_ABLATION_METHOD_IDS:
        match = get_method(method_id)
        assert callable(match), f"{method_id} did not resolve to a callable"
        params = tuple(inspect.signature(match).parameters)
        assert params == EXPECTED_PARAMETERS, (
            f"{method_id} signature parameters {params} != {EXPECTED_PARAMETERS}"
        )


# --------------------------------------------------------------------------- #
# Req 1.4: same result type and the same Req 1.1 fields across Methods on one
# shared Instance.
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("1.1", "1.4")
def test_same_result_type_and_fields_across_runnable_methods():
    """Every runnable Method returns the same result type with all Req 1.1 fields (Req 1.4)."""
    players, games, config = _shared_instance(_WIN_START_UTC, _WIN_END_UTC)

    for method_id in RUNNABLE_METHOD_IDS:
        match = get_method(method_id)
        result = match(players, games, config)

        # Same result type across every Method (Req 1.4).
        assert isinstance(result, MatchResult), (
            f"{method_id} did not return a MatchResult"
        )

        # Raw_Assignment present (Req 1.1).
        assert isinstance(result.raw, tuple)
        # Runtime is a non-negative number of seconds (Req 1.1).
        assert isinstance(result.runtime_s, float)
        assert result.runtime_s >= 0.0

        # The Evaluator-computed fields of Req 1.1 are all present (Req 1.4).
        evaluation = result.evaluation
        for field_name in EVALUATION_FIELDS:
            assert hasattr(evaluation, field_name), (
                f"{method_id} result missing Req 1.1 field {field_name!r}"
            )

        # Per-Game unfilled covers every Game in G (Req 1.1).
        assert set(evaluation.unfilled) == {"gA"}
        # The four Constraint_Violation counts are present and non-negative (Req 1.1).
        assert set(evaluation.violations) == {
            "ineligible",
            "over_capacity",
            "overlap",
            "duplicate",
        }
        assert all(v >= 0 for v in evaluation.violations.values())
        # Static_Objective is the lexicographic (|formed|, quality) pair (Req 1.1).
        assert isinstance(evaluation.static_obj, tuple)
        assert len(evaluation.static_obj) == 2

        # The hand instance forms gA for every Method, so the fields agree on it.
        assert "gA" in evaluation.formed
        assert evaluation.unfilled["gA"] == 0


# --------------------------------------------------------------------------- #
# Req 1.8: +02:00 and the equivalent UTC produce identical Final_Assignments.
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("1.8")
def test_plus_two_offset_matches_utc_final_assignment():
    """The same Instance at +02:00 and in UTC yields identical Final_Assignments (Req 1.8)."""
    utc_players, utc_games, utc_config = _shared_instance(
        _WIN_START_UTC, _WIN_END_UTC
    )
    off_players, off_games, off_config = _shared_instance(
        _WIN_START_PLUS2, _WIN_END_PLUS2
    )

    # Sanity: the +02:00 bounds really are the same instants as the UTC bounds,
    # so this is a timezone-normalization test, not a different instance.
    assert _WIN_START_PLUS2.astimezone(UTC) == _WIN_START_UTC
    assert _WIN_END_PLUS2.astimezone(UTC) == _WIN_END_UTC

    for method_id in RUNNABLE_METHOD_IDS:
        match = get_method(method_id)
        utc_result = match(utc_players, utc_games, utc_config)
        off_result = match(off_players, off_games, off_config)

        assert utc_result.evaluation.final == off_result.evaluation.final, (
            f"{method_id}: +02:00 Final_Assignment "
            f"{off_result.evaluation.final} != UTC {utc_result.evaluation.final}"
        )
        # The expected Final_Assignment for this hand instance: both Players in gA.
        assert utc_result.evaluation.final == frozenset(
            {("p1", "gA"), ("p2", "gA")}
        )
