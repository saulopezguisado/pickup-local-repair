"""Canonical JSON serialization for Instances (Req 2.6, 2.8, 2.9).

``dumps(instance) -> str`` produces a canonical, deterministic JSON string:
object keys are sorted (``sort_keys=True``), separators are compact
(``(",", ":")``), ``allow_nan=False`` rejects NaN/inf, floats are emitted via
Python's shortest round-tripping ``repr`` (the stdlib ``json`` encoder's default)
so finite floats survive a round trip bit-identically, and timestamps are
ISO-8601 UTC ending in ``Z``. Player and Game **order is preserved** (it is
meaningful for B2): arrays keep their element order while only object keys are
sorted. ``explicit_edges`` is emitted as a sorted list of ``[player_id,
game_id]`` pairs (or ``null``). A ``schema_version`` field is included. The same
Instance serialized twice yields byte-identical output (Req 2.9).

``loads(s) -> Instance`` parses the JSON and reconstructs ``Player``/``Game``/
``Config``/``Instance`` through the model constructors, so every Req 2.1-2.5
validation runs. Invalid JSON syntax, a missing required field, or JSON that
describes an invalid Instance raises ``ValidationError`` naming the failing
field/check (Req 2.8).

Only the standard library is used here (Req 1.2).
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from typing import Any

from engine.model import Config, Game, Instance, Player, ValidationError
from engine.timeutil import to_utc

__all__ = ["SCHEMA_VERSION", "dumps", "loads"]

# Version of the on-disk JSON shape. Bump if the structure changes.
SCHEMA_VERSION = 1

# Config field name -> whether it holds a frozenset that must serialize as a
# sorted list. Derived from the dataclass so new Config fields are picked up
# automatically; only ``ablation`` is a frozenset today.
_CONFIG_FIELD_NAMES = tuple(f.name for f in dataclasses.fields(Config))


# ---------------------------------------------------------------------------
# Datetime <-> ISO-8601 'Z'
# ---------------------------------------------------------------------------
def _dt_to_z(dt: datetime) -> str:
    """Format an aware UTC datetime as ISO-8601 ending in ``Z`` (whole seconds).

    The model stores times already normalized to UTC with zero microseconds, so
    this emits e.g. ``2024-01-01T00:00:00Z``.
    """
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.replace(microsecond=0, tzinfo=None).isoformat() + "Z"


def _z_to_dt(value: Any, entity: str, field: str) -> datetime:
    """Parse an ISO-8601 ``...Z`` string back to an aware UTC datetime.

    Raises ``ValidationError`` naming ``entity``/``field`` when the value is not
    a string or cannot be parsed. The final UTC normalization goes through
    ``to_utc`` so stored times are expressed in UTC (Req 1.8); the model
    constructors re-validate afterwards.
    """
    if not isinstance(value, str):
        raise ValidationError(
            [(entity, field, f"expected an ISO-8601 timestamp string, got {type(value).__name__}")]
        )
    text = value
    # Accept a trailing 'Z' (the canonical form) or an explicit offset.
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValidationError(
            [(entity, field, f"invalid ISO-8601 timestamp {value!r}: {exc}")]
        ) from exc
    if parsed.tzinfo is None:
        raise ValidationError(
            [(entity, field, f"timestamp {value!r} is missing a timezone/'Z' suffix")]
        )
    return to_utc(parsed, entity, field)


# ---------------------------------------------------------------------------
# Serialize (Instance -> canonical JSON)
# ---------------------------------------------------------------------------
def _player_to_obj(p: Player) -> dict[str, Any]:
    return {
        "id": p.id,
        "lat": p.lat,
        "lon": p.lon,
        "avail_start": _dt_to_z(p.avail_start),
        "avail_end": _dt_to_z(p.avail_end),
    }


def _game_to_obj(g: Game) -> dict[str, Any]:
    return {
        "id": g.id,
        "lat": g.lat,
        "lon": g.lon,
        "start": _dt_to_z(g.start),
        "end": _dt_to_z(g.end),
        "min_players": g.min_players,
        "max_players": g.max_players,
    }


def _config_to_obj(c: Config) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for name in _CONFIG_FIELD_NAMES:
        value = getattr(c, name)
        if isinstance(value, frozenset):
            # Deterministic: emit as a sorted list (e.g. ablation flags).
            obj[name] = sorted(value)
        else:
            obj[name] = value
    return obj


def dumps(instance: Instance) -> str:
    """Serialize an Instance to canonical, deterministic JSON (Req 2.6, 2.9)."""
    if instance.explicit_edges is None:
        edges: Any = None
    else:
        # Sorted list of [player_id, game_id] pairs for determinism.
        edges = [list(pair) for pair in sorted(instance.explicit_edges)]

    obj = {
        "schema_version": SCHEMA_VERSION,
        "config": _config_to_obj(instance.config),
        "players": [_player_to_obj(p) for p in instance.players],
        "games": [_game_to_obj(g) for g in instance.games],
        "explicit_edges": edges,
        "metadata": instance.metadata,
    }
    # sort_keys sorts object keys only; JSON arrays keep element order, so the
    # players/games order is preserved. allow_nan=False rejects NaN/inf. Floats
    # use the stdlib shortest-repr encoder (bit-identical round trip for finite
    # floats).
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


# ---------------------------------------------------------------------------
# Deserialize (JSON -> Instance, with full validation)
# ---------------------------------------------------------------------------
def _require(obj: Any, key: str, entity: str) -> Any:
    if not isinstance(obj, dict):
        raise ValidationError([(entity, key, f"expected a JSON object, got {type(obj).__name__}")])
    if key not in obj:
        raise ValidationError([(entity, key, "required field is missing")])
    return obj[key]


def _player_from_obj(obj: Any, index: int) -> Player:
    entity = f"players[{index}]"
    pid = _require(obj, "id", entity)
    name = pid if isinstance(pid, str) and pid != "" else entity
    # Build through the constructor so Req 2.1 validation runs and reports via
    # ValidationError. Missing fields are reported first with the entity name.
    return Player(
        id=pid,
        lat=_require(obj, "lat", name),
        lon=_require(obj, "lon", name),
        avail_start=_z_to_dt(_require(obj, "avail_start", name), name, "avail_start"),
        avail_end=_z_to_dt(_require(obj, "avail_end", name), name, "avail_end"),
    )


def _game_from_obj(obj: Any, index: int) -> Game:
    entity = f"games[{index}]"
    gid = _require(obj, "id", entity)
    name = gid if isinstance(gid, str) and gid != "" else entity
    return Game(
        id=gid,
        lat=_require(obj, "lat", name),
        lon=_require(obj, "lon", name),
        start=_z_to_dt(_require(obj, "start", name), name, "start"),
        end=_z_to_dt(_require(obj, "end", name), name, "end"),
        min_players=_require(obj, "min_players", name),
        max_players=_require(obj, "max_players", name),
    )


def _config_from_obj(obj: Any) -> Config:
    entity = "Config"
    if not isinstance(obj, dict):
        raise ValidationError([(entity, "config", f"expected a JSON object, got {type(obj).__name__}")])
    kwargs: dict[str, Any] = {}
    for name in _CONFIG_FIELD_NAMES:
        if name not in obj:
            # Fields with dataclass defaults may be omitted; required fields
            # (those without a default) must be present.
            field_def = next(f for f in dataclasses.fields(Config) if f.name == name)
            has_default = (
                field_def.default is not dataclasses.MISSING
                or field_def.default_factory is not dataclasses.MISSING  # type: ignore[misc]
            )
            if not has_default:
                raise ValidationError([(entity, name, "required field is missing")])
            continue
        value = obj[name]
        if name == "ablation" and isinstance(value, list):
            value = frozenset(value)
        kwargs[name] = value
    return Config(**kwargs)


def loads(s: str) -> Instance:
    """Deserialize canonical JSON back to a validated Instance (Req 2.6, 2.8).

    Reconstruction goes through the model constructors, so all Req 2.1-2.5
    validation runs. Invalid syntax, a missing required field, or JSON
    describing an invalid Instance raises ``ValidationError`` naming the failing
    field/check.
    """
    if not isinstance(s, str):
        raise ValidationError(
            [("<json>", "input", f"expected a JSON string, got {type(s).__name__}")]
        )
    try:
        obj = json.loads(s)
    except json.JSONDecodeError as exc:
        raise ValidationError(
            [("<json>", "syntax", f"invalid JSON syntax: {exc}")]
        ) from exc

    if not isinstance(obj, dict):
        raise ValidationError(
            [("<json>", "root", f"top-level JSON value must be an object, got {type(obj).__name__}")]
        )

    config = _config_from_obj(_require(obj, "config", "<json>"))

    players_raw = _require(obj, "players", "<json>")
    if not isinstance(players_raw, list):
        raise ValidationError(
            [("<json>", "players", f"expected a JSON array, got {type(players_raw).__name__}")]
        )
    players = tuple(_player_from_obj(p, i) for i, p in enumerate(players_raw))

    games_raw = _require(obj, "games", "<json>")
    if not isinstance(games_raw, list):
        raise ValidationError(
            [("<json>", "games", f"expected a JSON array, got {type(games_raw).__name__}")]
        )
    games = tuple(_game_from_obj(g, i) for i, g in enumerate(games_raw))

    edges_raw = _require(obj, "explicit_edges", "<json>")
    if edges_raw is None:
        explicit_edges = None
    else:
        if not isinstance(edges_raw, list):
            raise ValidationError(
                [("explicit_edges", "value", f"expected a JSON array or null, got {type(edges_raw).__name__}")]
            )
        pairs: list[tuple[str, str]] = []
        for pair in edges_raw:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValidationError(
                    [("explicit_edges", str(pair), "edge must be a [player_id, game_id] pair")]
                )
            pairs.append((pair[0], pair[1]))
        explicit_edges = frozenset(pairs)

    metadata = _require(obj, "metadata", "<json>")
    if not isinstance(metadata, dict):
        raise ValidationError(
            [("<json>", "metadata", f"expected a JSON object, got {type(metadata).__name__}")]
        )

    # Instance runs duplicate-id and explicit-edge validation (Req 2.5, 4.8).
    return Instance(
        players=players,
        games=games,
        config=config,
        metadata=metadata,
        explicit_edges=explicit_edges,
    )
