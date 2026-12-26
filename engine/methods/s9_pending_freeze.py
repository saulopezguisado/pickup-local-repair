"""Deterministic pre-freeze refusal target for S9 static/recovery aliases.

Before the R5 method freeze, ``S9-Static-Main`` and every ``S9-Recovery-*``
registry target resolve here. The callable intentionally performs no matching
and raises :class:`NotFrozenError`, so a protected run cannot accidentally use
an unselected static method. Development diagnostics and the development-only
``S9-B3-repair`` id never use this target.
"""

from __future__ import annotations

from typing import Any

__all__ = ["NotFrozenError", "match"]


class NotFrozenError(RuntimeError):
    """Raised when an S9 stable alias is invoked before the R5 freeze."""


def match(players: Any, games: Any, config: Any) -> Any:
    """Refuse a pre-freeze S9 static or combined recovery invocation.

    The common Engine ``match(players, games, config)`` signature is retained
    so registry resolution and signature checks behave like any other method.
    """
    raise NotFrozenError(
        "S9 static target is pending the R5 method/config freeze: approve the "
        "selected candidate or B3-repair fallback, write the freeze record, "
        "and transition S9-Static-Main and every S9-Recovery-* target before "
        "running a protected S9 experiment."
    )