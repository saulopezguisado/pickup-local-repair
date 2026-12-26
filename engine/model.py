"""Data model and validation for the PitchUp engine.

Implements the public data types and their validation (Req 1.5, 1.8, 1.9, 1.10,
2.1-2.5):

- Exceptions: ``EngineError``, ``ValidationError`` (a ``ValueError`` subclass
  carrying a ``.failures`` list), ``SolverError``.
- Frozen dataclasses: ``Player``, ``Game``, ``Config``, ``Instance``.

Each constructor collects **all** failing checks before raising a single
``ValidationError`` (Req 2.4). Timezone-aware datetimes are normalized to UTC and
checked for sub-second components via :mod:`engine.timeutil`; aware non-UTC
offsets convert to the same UTC instant (Req 1.8). ``Instance`` additionally
checks for duplicate Player ids and duplicate Game ids separately (Req 2.5) and
validates any explicitly supplied eligible-edge set (Req 4.8).

Only the standard library is used here (Req 1.2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Optional

from engine.timeutil import to_engine_time, to_utc

__all__ = [
    "EngineError",
    "ValidationError",
    "SolverError",
    "Player",
    "Game",
    "Config",
    "Instance",
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class EngineError(Exception):
    """Base class for errors raised by the PitchUp engine."""


class ValidationError(EngineError, ValueError):
    """Raised when an input fails validation.

    ``failures`` lists every failing check as a tuple
    ``(entity, field, message)`` where ``entity`` is the offending Player or
    Game identifier (or the literal ``"Config"``), ``field`` is the offending
    field, and ``message`` describes the failure. A single ``ValidationError``
    carries *all* failures collected during a construction (Req 2.4).
    """

    def __init__(self, failures: list[tuple[str, str, str]]):
        self.failures: list[tuple[str, str, str]] = list(failures)
        summary = "; ".join(
            f"{entity}.{fld}: {msg}" for entity, fld, msg in self.failures
        )
        super().__init__(
            f"{len(self.failures)} validation failure(s): {summary}"
            if self.failures
            else "validation failed"
        )


class SolverError(EngineError):
    """Raised when an underlying solver fails to produce a usable result."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _is_finite_number(x: Any) -> bool:
    """True iff ``x`` is a real number (not bool) that is finite."""
    # bool is a subclass of int; a bool is never an acceptable coordinate value.
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float)):
        return False
    return math.isfinite(float(x))


def _check_lat(
    failures: list[tuple[str, str, str]], entity: str, field_name: str, value: Any
) -> None:
    if not _is_finite_number(value):
        failures.append((entity, field_name, "latitude must be a finite number"))
    elif not (-90.0 <= float(value) <= 90.0):
        failures.append((entity, field_name, "latitude must be in [-90, 90]"))


def _check_lon(
    failures: list[tuple[str, str, str]], entity: str, field_name: str, value: Any
) -> None:
    if not _is_finite_number(value):
        failures.append((entity, field_name, "longitude must be a finite number"))
    elif not (-180.0 <= float(value) <= 180.0):
        failures.append((entity, field_name, "longitude must be in [-180, 180]"))


def _check_nonempty_str_id(
    failures: list[tuple[str, str, str]], entity: str, value: Any
) -> None:
    if not isinstance(value, str) or value == "":
        failures.append((entity, "id", "identifier must be a non-empty string"))


def _engine_time_or_fail(
    failures: list[tuple[str, str, str]],
    entity: str,
    field_name: str,
    value: Any,
) -> Optional[int]:
    """Return Engine_Time for ``value`` or append a failure and return None.

    Collects naive-datetime (Req 1.5) and sub-second (Req 1.10) failures without
    raising, so that an entity's remaining checks still run.
    """
    try:
        return to_engine_time(value, entity, field_name)
    except ValidationError as exc:
        failures.extend(exc.failures)
        return None


def _utc_or_none(value: Any, entity: str, field_name: str) -> Any:
    """Normalize an aware datetime to UTC for storage, or return it unchanged.

    Any validation failure is ignored here (it is reported by
    ``_engine_time_or_fail``); this helper only normalizes already-valid aware
    datetimes so stored times are expressed in UTC (Req 1.8).
    """
    try:
        return to_utc(value, entity, field_name)
    except ValidationError:
        return value


# ---------------------------------------------------------------------------
# Player
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Player:
    """A player with a location and an availability window.

    ``avail_start`` and ``avail_end`` are timezone-aware datetimes stored in UTC
    (Req 1.8). Validation (Req 2.1) collects all failing checks before raising.
    """

    id: str
    lat: float
    lon: float
    avail_start: datetime
    avail_end: datetime

    def __post_init__(self) -> None:
        failures: list[tuple[str, str, str]] = []
        entity = self.id if isinstance(self.id, str) and self.id != "" else "<player>"
        _check_nonempty_str_id(failures, entity, self.id)
        _check_lat(failures, entity, "lat", self.lat)
        _check_lon(failures, entity, "lon", self.lon)

        start_s = _engine_time_or_fail(failures, entity, "avail_start", self.avail_start)
        end_s = _engine_time_or_fail(failures, entity, "avail_end", self.avail_end)
        if start_s is not None and end_s is not None and not (start_s < end_s):
            failures.append(
                (entity, "avail_start", "availability start must be before end (a < b)")
            )

        if failures:
            raise ValidationError(failures)

        # Store the UTC-normalized datetimes (Req 1.8). Frozen dataclass: use
        # object.__setattr__.
        object.__setattr__(
            self, "avail_start", _utc_or_none(self.avail_start, entity, "avail_start")
        )
        object.__setattr__(
            self, "avail_end", _utc_or_none(self.avail_end, entity, "avail_end")
        )


# ---------------------------------------------------------------------------
# Game
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Game:
    """A game with a location, a time interval, and roster bounds L_j, U_j.

    ``start`` and ``end`` are timezone-aware datetimes stored in UTC (Req 1.8).
    ``min_players`` (L_j) and ``max_players`` (U_j) must be of integer type;
    booleans and floats are rejected via ``type(x) is int`` (Req 2.2). Validation
    collects all failing checks before raising.
    """

    id: str
    lat: float
    lon: float
    start: datetime
    end: datetime
    min_players: int
    max_players: int

    def __post_init__(self) -> None:
        failures: list[tuple[str, str, str]] = []
        entity = self.id if isinstance(self.id, str) and self.id != "" else "<game>"
        _check_nonempty_str_id(failures, entity, self.id)
        _check_lat(failures, entity, "lat", self.lat)
        _check_lon(failures, entity, "lon", self.lon)

        start_s = _engine_time_or_fail(failures, entity, "start", self.start)
        end_s = _engine_time_or_fail(failures, entity, "end", self.end)
        if start_s is not None and end_s is not None and not (start_s < end_s):
            failures.append((entity, "start", "game start must be before end (s < e)"))

        # L_j and U_j must be exactly int (reject bool and float) (Req 2.2).
        l_ok = type(self.min_players) is int
        u_ok = type(self.max_players) is int
        if not l_ok:
            failures.append(
                (
                    entity,
                    "min_players",
                    "min_players (L) must be of integer type (bool and float rejected)",
                )
            )
        if not u_ok:
            failures.append(
                (
                    entity,
                    "max_players",
                    "max_players (U) must be of integer type (bool and float rejected)",
                )
            )
        if l_ok and u_ok and not (1 <= self.min_players <= self.max_players):
            failures.append(
                (entity, "min_players", "roster bounds must satisfy 1 <= L <= U")
            )

        if failures:
            raise ValidationError(failures)

        object.__setattr__(self, "start", _utc_or_none(self.start, entity, "start"))
        object.__setattr__(self, "end", _utc_or_none(self.end, entity, "end"))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# Allowed Config.overlap_norm values (decision D22). "game" divides the overlap
# by the Game length (the Req 3.4 formula, the default); "player" divides it by
# the Player's window length.
OVERLAP_NORMS: tuple[str, ...] = ("game", "player")


@dataclass(frozen=True)
class Config:
    """Run parameters.

    Field names and defaults match the design's Data types section. ``beta`` is
    validated in every Config but read only by the Weighted_Variant (Req 2.3).
    """

    radius_mi: float  # r > 0
    tau: float  # (0, 1]
    alpha: float  # [0, 1]
    beta: float  # >= 0, validated always
    gamma: float  # >= 0
    seed: int  # >= 0
    cpsat_max_time_s: float = 60.0
    cpsat_max_deterministic_time: float = 30.0
    cpsat_num_workers: int = 1
    cpsat_interleave_search: bool = False
    cost_scale: int = 10_000  # S, shared by B3 and B5
    encoding: str = "two-stage"
    ablation: frozenset = frozenset()
    overlap_norm: str = "game"  # "game" (Req 3.4, default) or "player" (D22)

    def __post_init__(self) -> None:
        failures: list[tuple[str, str, str]] = []
        entity = "Config"

        # r finite and > 0.
        if not _is_finite_number(self.radius_mi) or not (float(self.radius_mi) > 0.0):
            failures.append((entity, "radius_mi", "r must be finite and > 0"))
        # tau in (0, 1].
        if not _is_finite_number(self.tau) or not (0.0 < float(self.tau) <= 1.0):
            failures.append((entity, "tau", "tau must be in (0, 1]"))
        # alpha in [0, 1].
        if not _is_finite_number(self.alpha) or not (0.0 <= float(self.alpha) <= 1.0):
            failures.append((entity, "alpha", "alpha must be in [0, 1]"))
        # beta finite and >= 0 (always validated).
        if not _is_finite_number(self.beta) or not (float(self.beta) >= 0.0):
            failures.append((entity, "beta", "beta must be finite and >= 0"))
        # gamma finite and >= 0.
        if not _is_finite_number(self.gamma) or not (float(self.gamma) >= 0.0):
            failures.append((entity, "gamma", "gamma must be finite and >= 0"))
        # seed non-negative int (reject bool and float).
        if type(self.seed) is not int or self.seed < 0:
            failures.append(
                (entity, "seed", "seed must be a non-negative integer")
            )
        # overlap_norm is "game" or "player" (Req 2.3, decision D22).
        if not isinstance(self.overlap_norm, str) or self.overlap_norm not in OVERLAP_NORMS:
            failures.append(
                (entity, "overlap_norm", 'overlap_norm must be "game" or "player"')
            )

        # Every time limit finite and > 0 seconds.
        for lim_field in ("cpsat_max_time_s", "cpsat_max_deterministic_time"):
            value = getattr(self, lim_field)
            if not _is_finite_number(value) or not (float(value) > 0.0):
                failures.append(
                    (entity, lim_field, "time limit must be finite and > 0 seconds")
                )

        if failures:
            raise ValidationError(failures)


# ---------------------------------------------------------------------------
# Instance
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Instance:
    """A fully specified matching instance (P, G, Config) plus metadata.

    ``players`` order is the arrival order used by B2. ``explicit_edges``, when
    present, supplies the eligible-edge set directly (Req 4.7). Duplicate Player
    ids and duplicate Game ids are checked separately; a Player and a Game may
    share an id (Req 2.5).
    """

    players: tuple[Player, ...]
    games: tuple[Game, ...]
    config: Config
    metadata: Mapping[str, Any] = field(default_factory=dict)
    explicit_edges: Optional[frozenset] = None

    def __post_init__(self) -> None:
        # Normalize players/games to tuples so inputs are immutable.
        object.__setattr__(self, "players", tuple(self.players))
        object.__setattr__(self, "games", tuple(self.games))

        failures: list[tuple[str, str, str]] = []

        # Duplicate Player ids (checked independently of Game ids) (Req 2.5).
        seen_players: dict[str, int] = {}
        for p in self.players:
            seen_players[p.id] = seen_players.get(p.id, 0) + 1
        for pid, count in seen_players.items():
            if count > 1:
                failures.append(
                    (pid, "id", f"duplicate Player identifier (appears {count} times)")
                )

        # Duplicate Game ids (checked independently of Player ids) (Req 2.5).
        seen_games: dict[str, int] = {}
        for g in self.games:
            seen_games[g.id] = seen_games.get(g.id, 0) + 1
        for gid, count in seen_games.items():
            if count > 1:
                failures.append(
                    (gid, "id", f"duplicate Game identifier (appears {count} times)")
                )

        # Explicit edge set validation (Req 4.8): no unknown id, no duplicate
        # pair. ``explicit_edges`` as a frozenset cannot carry duplicates, so a
        # non-frozenset iterable is scanned for duplicate pairs explicitly.
        if self.explicit_edges is not None:
            player_ids = set(seen_players)
            game_ids = set(seen_games)
            seen_pairs: set[tuple[str, str]] = set()
            for pair in self.explicit_edges:
                try:
                    pid, gid = pair
                except (TypeError, ValueError):
                    failures.append(
                        ("explicit_edges", str(pair), "edge must be a (player_id, game_id) pair")
                    )
                    continue
                if pid not in player_ids:
                    failures.append(
                        ("explicit_edges", f"({pid}, {gid})", f"unknown Player id {pid!r}")
                    )
                if gid not in game_ids:
                    failures.append(
                        ("explicit_edges", f"({pid}, {gid})", f"unknown Game id {gid!r}")
                    )
                if (pid, gid) in seen_pairs:
                    failures.append(
                        ("explicit_edges", f"({pid}, {gid})", "duplicate explicit edge pair")
                    )
                seen_pairs.add((pid, gid))

        if failures:
            raise ValidationError(failures)

        # Store explicit_edges as a frozenset of tuples when supplied.
        if self.explicit_edges is not None:
            object.__setattr__(
                self,
                "explicit_edges",
                frozenset((p, g) for p, g in self.explicit_edges),
            )
