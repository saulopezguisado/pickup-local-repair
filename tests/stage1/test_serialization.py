"""Stage 1 unit tests for JSON deserialization validation (Req 2.8).

Req 2.8: IF JSON passed to deserialization is syntactically invalid, lacks a
required field, or describes an Instance that fails any validation in criteria
2.1-2.5, THEN THE Engine SHALL raise a validation error naming the failing field
or check and SHALL NOT return an Instance.

These example/edge-case tests complement the round-trip/determinism property
test in ``tests/stage1/test_prop_serialization.py``. They are *not* optional:
the Req 19.7 coverage check (task 21.1) needs Req 2.8 exercised by at least one
test, so every test here carries ``@pytest.mark.criteria("2.8")``.

Strategy: build a known-valid Instance, serialize it with
:func:`engine.serialization.dumps`, parse that canonical JSON back to a plain
dict, mutate the dict to craft each invalid case, re-dump via the stdlib
``json`` module, and assert :func:`engine.serialization.loads` raises
``ValidationError`` naming the failing field/check (either in the
``.failures`` tuples or in the message).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from engine.model import Config, Game, Instance, Player, ValidationError
from engine.serialization import dumps, loads

UTC = timezone.utc

_T0 = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_T1 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)


def _valid_instance() -> Instance:
    """A small, fully valid Instance with two players and one game."""
    players = (
        Player(id="p1", lat=40.0, lon=-80.0, avail_start=_T0, avail_end=_T1),
        Player(id="p2", lat=41.0, lon=-81.0, avail_start=_T0, avail_end=_T1),
    )
    games = (
        Game(
            id="g1",
            lat=40.5,
            lon=-80.5,
            start=_T0,
            end=_T1,
            min_players=1,
            max_players=4,
        ),
    )
    config = Config(radius_mi=10.0, tau=0.5, alpha=0.5, beta=1.0, gamma=0.0, seed=0)
    return Instance(players=players, games=games, config=config)


def _valid_dict() -> dict:
    """Round-trip the valid Instance through canonical JSON to a plain dict.

    Mutating the returned dict and re-dumping via ``json.dumps`` yields the
    invalid JSON strings used by the tests below.
    """
    return json.loads(dumps(_valid_instance()))


def _messages(exc) -> str:
    """All failure messages plus the exception string, lowercased, joined."""
    parts = [str(exc.value)]
    for entity, field, msg in exc.value.failures:
        parts.extend([str(entity), str(field), str(msg)])
    return " ".join(parts).lower()


def _entities_fields(exc) -> set[tuple[str, str]]:
    """The ``(entity, field)`` pairs named by a ValidationError."""
    return {(entity, field) for entity, field, _ in exc.value.failures}


def test_valid_json_round_trips_without_error():
    """Sanity check: the untouched canonical JSON loads back to an Instance."""
    inst = loads(dumps(_valid_instance()))
    assert isinstance(inst, Instance)
    assert [p.id for p in inst.players] == ["p1", "p2"]
    assert [g.id for g in inst.games] == ["g1"]


# --------------------------------------------------------------------------- #
# Req 2.8 — syntactically invalid JSON
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("2.8")
def test_invalid_json_syntax_raises_naming_syntax():
    """A malformed JSON string raises ValidationError naming the syntax check."""
    broken = '{"config": {,}'  # not parseable JSON
    with pytest.raises(ValidationError) as exc:
        loads(broken)
    assert ("<json>", "syntax") in _entities_fields(exc)
    assert "syntax" in _messages(exc)


@pytest.mark.criteria("2.8")
def test_empty_string_is_invalid_syntax():
    """An empty string is not valid JSON and is reported as a syntax failure."""
    with pytest.raises(ValidationError) as exc:
        loads("")
    assert ("<json>", "syntax") in _entities_fields(exc)


# --------------------------------------------------------------------------- #
# Req 2.8 — missing required field
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("2.8")
def test_missing_top_level_config_raises_naming_config():
    """Dropping the top-level ``config`` names it as the missing field."""
    data = _valid_dict()
    del data["config"]
    with pytest.raises(ValidationError) as exc:
        loads(json.dumps(data))
    assert ("<json>", "config") in _entities_fields(exc)
    assert "config" in _messages(exc)
    assert "missing" in _messages(exc)


@pytest.mark.criteria("2.8")
def test_missing_top_level_players_raises_naming_players():
    """Dropping the top-level ``players`` names it as the missing field."""
    data = _valid_dict()
    del data["players"]
    with pytest.raises(ValidationError) as exc:
        loads(json.dumps(data))
    assert ("<json>", "players") in _entities_fields(exc)
    assert "players" in _messages(exc)


@pytest.mark.criteria("2.8")
def test_missing_top_level_games_raises_naming_games():
    """Dropping the top-level ``games`` names it as the missing field."""
    data = _valid_dict()
    del data["games"]
    with pytest.raises(ValidationError) as exc:
        loads(json.dumps(data))
    assert ("<json>", "games") in _entities_fields(exc)
    assert "games" in _messages(exc)


@pytest.mark.criteria("2.8")
def test_player_missing_lat_raises_naming_lat():
    """A player object without ``lat`` is rejected naming the lat field."""
    data = _valid_dict()
    del data["players"][0]["lat"]
    with pytest.raises(ValidationError) as exc:
        loads(json.dumps(data))
    # The field name is reported; the entity is the player's id ("p1").
    fields = {field for _, field, _ in exc.value.failures}
    assert "lat" in fields
    assert "lat" in _messages(exc)
    assert "missing" in _messages(exc)


@pytest.mark.criteria("2.8")
def test_config_missing_required_field_raises_naming_it():
    """A config without a required field (``tau``) names that field."""
    data = _valid_dict()
    del data["config"]["tau"]
    with pytest.raises(ValidationError) as exc:
        loads(json.dumps(data))
    assert ("Config", "tau") in _entities_fields(exc)
    assert "tau" in _messages(exc)
    assert "missing" in _messages(exc)


# --------------------------------------------------------------------------- #
# Req 2.8 — syntactically valid JSON describing an INVALID Instance
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("2.8")
def test_game_with_L_greater_than_U_raises_naming_min_players():
    """A game with L > U (describes an invalid Instance) names min_players."""
    data = _valid_dict()
    data["games"][0]["min_players"] = 5
    data["games"][0]["max_players"] = 4
    with pytest.raises(ValidationError) as exc:
        loads(json.dumps(data))
    fields = {field for _, field, _ in exc.value.failures}
    assert "min_players" in fields
    assert "l <= u" in _messages(exc) or "1 <= l <= u" in _messages(exc)


@pytest.mark.criteria("2.8")
def test_player_lat_out_of_range_raises_naming_lat():
    """A player latitude outside [-90, 90] names the lat field/check."""
    data = _valid_dict()
    data["players"][0]["lat"] = 123.0
    with pytest.raises(ValidationError) as exc:
        loads(json.dumps(data))
    fields = {field for _, field, _ in exc.value.failures}
    assert "lat" in fields
    assert "lat" in _messages(exc) or "latitude" in _messages(exc)


@pytest.mark.criteria("2.8")
def test_duplicate_player_ids_raises_naming_the_id():
    """Two players sharing an id (invalid Instance) names the duplicated id."""
    data = _valid_dict()
    data["players"][1]["id"] = data["players"][0]["id"]  # both "p1"
    with pytest.raises(ValidationError) as exc:
        loads(json.dumps(data))
    assert ("p1", "id") in _entities_fields(exc)
    assert "duplicate" in _messages(exc)


@pytest.mark.criteria("2.8")
def test_no_instance_returned_on_invalid_input():
    """loads never returns a partial Instance when validation fails (Req 2.8)."""
    data = _valid_dict()
    data["games"][0]["min_players"] = 9
    data["games"][0]["max_players"] = 2
    with pytest.raises(ValidationError):
        loads(json.dumps(data))
