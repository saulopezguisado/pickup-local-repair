"""Stage 1 unit tests for the data model and validation (Req 1.5, 1.8, 1.9,
1.10, 2.1-2.5).

These are example/edge-case tests that complement the property tests in
``tests/stage1/test_prop_validation.py`` and ``test_prop_utc.py``. They are
*not* optional: the Req 19.7 coverage check (task 21.1) needs each listed
acceptance criterion exercised by at least one test, so every test here carries
``@pytest.mark.criteria(...)``.

They assert against the public contract of :mod:`engine.model`:

* A single ``ValidationError`` is raised per failed construction, carrying a
  ``.failures`` list of ``(entity, field, message)`` tuples (Req 2.4).
* Naive and sub-second datetimes are rejected naming entity+field (Req 1.5,
  1.10) for Player, Game, and Config time fields.
* An aware ``+02:00`` datetime and the equivalent UTC datetime produce equal
  Engine_Time / stored UTC time (Req 1.8, 1.9).
* ``min_players``/``max_players`` (L/U) reject bool and float (Req 2.2).
* A Player and a Game may share an id; duplicate Player/Game ids are reported
  separately, naming the kind (Req 2.5).
* Config range checks for r, tau, alpha, gamma, seed, time limits, and beta
  (validated even though only the Weighted_Variant reads it) (Req 2.3).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from engine.model import Config, Game, Instance, Player, ValidationError
from engine.timeutil import to_engine_time

# --------------------------------------------------------------------------- #
# Shared fixtures / helpers
# --------------------------------------------------------------------------- #

UTC = timezone.utc

# A valid aware availability / interval window used wherever a time field is not
# the thing under test.
_T0 = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_T1 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)


def _player(**overrides):
    """Construct a valid Player, overriding only the named fields."""
    kwargs = dict(
        id="p1",
        lat=40.0,
        lon=-80.0,
        avail_start=_T0,
        avail_end=_T1,
    )
    kwargs.update(overrides)
    return Player(**kwargs)


def _game(**overrides):
    """Construct a valid Game, overriding only the named fields."""
    kwargs = dict(
        id="g1",
        lat=40.0,
        lon=-80.0,
        start=_T0,
        end=_T1,
        min_players=7,
        max_players=11,
    )
    kwargs.update(overrides)
    return Game(**kwargs)


def _config(**overrides):
    """Construct a valid Config, overriding only the named fields."""
    kwargs = dict(
        radius_mi=10.0,
        tau=0.5,
        alpha=0.5,
        beta=1.0,
        gamma=0.0,
        seed=0,
    )
    kwargs.update(overrides)
    return Config(**kwargs)


def _fields(exc: ValidationError) -> set[tuple[str, str]]:
    """Return the ``(entity, field)`` pairs named by a ValidationError."""
    return {(entity, field) for entity, field, _ in exc.value.failures}


# --------------------------------------------------------------------------- #
# Req 1.5 — naive datetime rejected, naming entity + field
# --------------------------------------------------------------------------- #

_NAIVE = datetime(2024, 6, 1, 18, 0, 0)  # no tzinfo


@pytest.mark.criteria("1.5")
def test_naive_datetime_rejected_player_fields():
    """A naive availability bound is rejected naming the Player id + field."""
    with pytest.raises(ValidationError) as exc:
        _player(avail_start=_NAIVE)
    assert ("p1", "avail_start") in _fields(exc)

    with pytest.raises(ValidationError) as exc:
        _player(avail_end=_NAIVE)
    assert ("p1", "avail_end") in _fields(exc)


@pytest.mark.criteria("1.5")
def test_naive_datetime_rejected_game_fields():
    """A naive game interval bound is rejected naming the Game id + field."""
    with pytest.raises(ValidationError) as exc:
        _game(start=_NAIVE)
    assert ("g1", "start") in _fields(exc)

    with pytest.raises(ValidationError) as exc:
        _game(end=_NAIVE)
    assert ("g1", "end") in _fields(exc)


@pytest.mark.criteria("1.5")
def test_naive_datetime_message_identifies_naive():
    """The failure message explains the datetime is timezone-naive."""
    with pytest.raises(ValidationError) as exc:
        _player(avail_start=_NAIVE)
    messages = [m for _, _, m in exc.value.failures]
    assert any("naive" in m.lower() for m in messages)


# --------------------------------------------------------------------------- #
# Req 1.10 — sub-second (non-zero microsecond) datetime rejected
# --------------------------------------------------------------------------- #

_SUBSECOND = datetime(2024, 6, 1, 18, 0, 0, 500_000, tzinfo=UTC)


@pytest.mark.criteria("1.10")
def test_subsecond_datetime_rejected_player():
    """A non-zero microsecond availability bound is rejected naming the field."""
    with pytest.raises(ValidationError) as exc:
        _player(avail_start=_SUBSECOND)
    assert ("p1", "avail_start") in _fields(exc)
    messages = [m for _, _, m in exc.value.failures]
    assert any("second" in m.lower() for m in messages)


@pytest.mark.criteria("1.10")
def test_subsecond_datetime_rejected_game():
    """A non-zero microsecond game bound is rejected naming the field."""
    with pytest.raises(ValidationError) as exc:
        _game(end=_SUBSECOND)
    assert ("g1", "end") in _fields(exc)


# --------------------------------------------------------------------------- #
# Req 1.8, 1.9 — +02:00 aware and equivalent UTC produce equal Engine_Time
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("1.8", "1.9")
def test_offset_and_utc_equal_engine_time_direct():
    """``to_engine_time`` maps a +02:00 datetime and its UTC equivalent equally."""
    plus_two = datetime(2024, 6, 1, 20, 0, 0, tzinfo=timezone(timedelta(hours=2)))
    equivalent_utc = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
    assert to_engine_time(plus_two, "p", "f") == to_engine_time(
        equivalent_utc, "p", "f"
    )


@pytest.mark.criteria("1.8", "1.9")
def test_offset_and_utc_players_store_equal_times():
    """Two Players built from +02:00 and UTC store the same instant and
    yield equal Engine_Time for their stored times."""
    plus_two = datetime(2024, 6, 1, 20, 0, 0, tzinfo=timezone(timedelta(hours=2)))
    equivalent_utc = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)

    p_offset = _player(avail_start=plus_two)
    p_utc = _player(avail_start=equivalent_utc)

    # Stored times are normalized to UTC (same instant).
    assert p_offset.avail_start == p_utc.avail_start
    # Derived Engine_Time is identical.
    assert to_engine_time(
        p_offset.avail_start, "p1", "avail_start"
    ) == to_engine_time(p_utc.avail_start, "p1", "avail_start")


# --------------------------------------------------------------------------- #
# Req 2.2 — booleans and floats rejected for L/U; both fields reported
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("2.2")
def test_bool_rejected_for_L_and_U_both_reported():
    """``type(x) is int`` rejects bool for both L and U, reporting both."""
    with pytest.raises(ValidationError) as exc:
        _game(min_players=True, max_players=False)
    named = _fields(exc)
    assert ("g1", "min_players") in named
    assert ("g1", "max_players") in named


@pytest.mark.criteria("2.2")
def test_float_rejected_for_L_and_U_both_reported():
    """Float L/U are rejected (not silently truncated), reporting both."""
    with pytest.raises(ValidationError) as exc:
        _game(min_players=7.0, max_players=11.0)
    named = _fields(exc)
    assert ("g1", "min_players") in named
    assert ("g1", "max_players") in named


@pytest.mark.criteria("2.2")
def test_integer_L_U_accepted():
    """Plain integer L/U with 1 <= L <= U is accepted."""
    g = _game(min_players=7, max_players=11)
    assert g.min_players == 7
    assert g.max_players == 11


# --------------------------------------------------------------------------- #
# Req 2.4 — one ValidationError lists every failing check
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("2.4")
def test_all_failures_listed_in_single_error():
    """A single construction with several invalid fields raises ONE error whose
    ``.failures`` names every failing check."""
    with pytest.raises(ValidationError) as exc:
        Game(
            id="gbad",
            lat=200.0,  # out of range
            lon=-400.0,  # out of range
            start=_NAIVE,  # naive
            end=_T1,
            min_players=0,  # violates 1 <= L
            max_players=11,
        )
    named = _fields(exc)
    # Every independent failure appears in the one error's .failures list.
    assert ("gbad", "lat") in named
    assert ("gbad", "lon") in named
    assert ("gbad", "start") in named
    assert ("gbad", "min_players") in named
    # At least four distinct failing checks collected before raising.
    assert len(exc.value.failures) >= 4


# --------------------------------------------------------------------------- #
# Req 2.5 — id checks: Player+Game may share; duplicates named with kind
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("2.5")
def test_player_and_game_may_share_id():
    """A Player and a Game with the same id are accepted (sets checked
    separately)."""
    shared = "x1"
    inst = Instance(
        players=(_player(id=shared),),
        games=(_game(id=shared),),
        config=_config(),
    )
    assert inst.players[0].id == shared
    assert inst.games[0].id == shared


@pytest.mark.criteria("2.5")
def test_duplicate_player_ids_named_as_player():
    """Duplicate Player ids raise naming the duplicated id and that it is a
    Player."""
    with pytest.raises(ValidationError) as exc:
        Instance(
            players=(_player(id="dup"), _player(id="dup")),
            games=(_game(id="g1"),),
            config=_config(),
        )
    # The duplicated id is named as the entity, under the "id" field.
    assert ("dup", "id") in _fields(exc)
    message = "; ".join(m for _, _, m in exc.value.failures)
    assert "Player" in message


@pytest.mark.criteria("2.5")
def test_duplicate_game_ids_named_as_game():
    """Duplicate Game ids raise naming the duplicated id and that it is a
    Game."""
    with pytest.raises(ValidationError) as exc:
        Instance(
            players=(_player(id="p1"),),
            games=(_game(id="dupg"), _game(id="dupg")),
            config=_config(),
        )
    assert ("dupg", "id") in _fields(exc)
    message = "; ".join(m for _, _, m in exc.value.failures)
    assert "Game" in message


# --------------------------------------------------------------------------- #
# Req 2.3 — Config range checks (incl. beta validated always)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("2.3")
@pytest.mark.parametrize(
    "field,value",
    [
        ("radius_mi", 0.0),  # r <= 0
        ("radius_mi", -1.0),  # r <= 0
        ("tau", 0.0),  # tau outside (0, 1]
        ("tau", 1.5),  # tau outside (0, 1]
        ("alpha", -0.1),  # alpha outside [0, 1]
        ("alpha", 1.1),  # alpha outside [0, 1]
        ("gamma", -0.5),  # gamma < 0
        ("seed", -1),  # negative seed
        ("cpsat_max_time_s", 0.0),  # non-positive time limit
        ("cpsat_max_time_s", -5.0),  # non-positive time limit
        ("cpsat_max_deterministic_time", 0.0),  # non-positive time limit
    ],
)
def test_config_range_check_rejects(field, value):
    """Each out-of-range Config parameter is rejected naming Config + field."""
    with pytest.raises(ValidationError) as exc:
        _config(**{field: value})
    assert ("Config", field) in _fields(exc)


@pytest.mark.criteria("2.3")
@pytest.mark.parametrize("beta", [-0.1, -1.0, float("nan"), float("inf")])
def test_config_beta_validated_even_though_only_weighted_variant_reads_it(beta):
    """beta < 0 and non-finite beta are rejected, even though only the
    Weighted_Variant reads beta (Req 2.3)."""
    with pytest.raises(ValidationError) as exc:
        _config(beta=beta)
    assert ("Config", "beta") in _fields(exc)


@pytest.mark.criteria("2.3")
@pytest.mark.parametrize(
    "field,value",
    [
        ("radius_mi", float("nan")),
        ("radius_mi", float("inf")),
        ("tau", float("nan")),
        ("alpha", float("inf")),
        ("gamma", float("nan")),
    ],
)
def test_config_non_finite_numeric_params_rejected(field, value):
    """Non-finite (NaN/inf) numeric Config parameters are rejected."""
    with pytest.raises(ValidationError) as exc:
        _config(**{field: value})
    assert ("Config", field) in _fields(exc)


@pytest.mark.criteria("2.3")
def test_config_valid_boundaries_accepted():
    """Boundary-valid Config values (tau = 1, alpha in {0, 1}, seed 0,
    gamma 0) are accepted."""
    cfg = _config(tau=1.0, alpha=0.0, gamma=0.0, seed=0)
    assert cfg.tau == 1.0
    cfg2 = _config(alpha=1.0)
    assert cfg2.alpha == 1.0


# --------------------------------------------------------------------------- #
# Req 2.1 — Player field validation (id, lat/lon ranges, a < b)
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("2.1")
def test_player_empty_id_rejected():
    """A Player with an empty-string identifier is rejected naming the id
    field."""
    with pytest.raises(ValidationError) as exc:
        _player(id="")
    named = {field for _, field, _ in exc.value.failures}
    assert "id" in named


@pytest.mark.criteria("2.1")
@pytest.mark.parametrize(
    "field,value",
    [
        ("lat", 90.1),  # latitude out of [-90, 90]
        ("lat", -90.1),
        ("lon", 180.1),  # longitude out of [-180, 180]
        ("lon", -180.1),
        ("lat", float("nan")),  # non-finite coordinate
    ],
)
def test_player_coordinate_range_rejected(field, value):
    """Out-of-range or non-finite Player coordinates are rejected naming the
    offending field."""
    with pytest.raises(ValidationError) as exc:
        _player(**{field: value})
    assert ("p1", field) in _fields(exc)


@pytest.mark.criteria("2.1")
def test_player_avail_start_not_before_end_rejected():
    """A Player whose availability start is not before its end (a < b) is
    rejected."""
    with pytest.raises(ValidationError) as exc:
        _player(avail_start=_T1, avail_end=_T0)
    named = {field for _, field, _ in exc.value.failures}
    assert "avail_start" in named


@pytest.mark.criteria("2.1")
def test_valid_player_accepted():
    """A fully valid Player is accepted and stores UTC-aware bounds."""
    p = _player()
    assert p.id == "p1"
    assert p.avail_start.tzinfo is not None
    assert p.avail_start < p.avail_end
