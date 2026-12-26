"""Time handling for the PitchUp engine (Req 1.8, 1.9, 1.10).

Public types hold timezone-aware ``datetime`` values. On construction the Engine
converts each to UTC (Req 1.8) and derives **Engine_Time**: an integer number of
seconds since ``1970-01-01T00:00:00Z``, computed exactly as
``(dt_utc - EPOCH) // timedelta(seconds=1)`` after checking ``dt.microsecond == 0``
(Req 1.9). A naive datetime is rejected (Req 1.5); a non-zero microsecond
component is rejected (Req 1.10). Both rejections name the offending entity and
field.

Only the standard library is used here (Req 1.2).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

__all__ = ["EPOCH", "to_engine_time", "to_utc"]

# 1970-01-01T00:00:00Z, used as the fixed reference instant for Engine_Time.
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

# One second, used for the exact integer floor-division in to_engine_time.
_ONE_SECOND = timedelta(seconds=1)


def to_utc(dt: datetime, entity: str, field: str) -> datetime:
    """Return ``dt`` converted to the same instant in UTC.

    Rejects timezone-naive datetimes (Req 1.5) by raising ``ValidationError``
    naming ``entity`` and ``field``. An aware datetime with a non-UTC offset is
    converted to the same UTC instant (Req 1.8), so e.g. ``+02:00`` and the
    equivalent UTC value map to the same result.
    """
    # Local import avoids a circular import with engine.model (which imports
    # this module).
    from engine.model import ValidationError

    if not isinstance(dt, datetime):
        raise ValidationError(
            [(entity, field, f"expected a datetime, got {type(dt).__name__}")]
        )
    # A datetime is timezone-aware iff tzinfo is set and provides a UTC offset.
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        raise ValidationError(
            [(entity, field, "timezone-naive datetime; an aware datetime is required")]
        )
    return dt.astimezone(timezone.utc)


def to_engine_time(dt: datetime, entity: str, field: str) -> int:
    """Convert an aware ``datetime`` to Engine_Time (integer seconds since epoch).

    The datetime is first converted to UTC (Req 1.8). A non-zero microsecond
    component is rejected (Req 1.10) with a ``ValidationError`` naming ``entity``
    and ``field``. The result is computed exactly as
    ``(dt_utc - EPOCH) // timedelta(seconds=1)`` (Req 1.9).
    """
    from engine.model import ValidationError

    dt_utc = to_utc(dt, entity, field)
    if dt_utc.microsecond != 0:
        raise ValidationError(
            [
                (
                    entity,
                    field,
                    "non-zero sub-second (microsecond) component; whole seconds required",
                )
            ]
        )
    return (dt_utc - EPOCH) // _ONE_SECOND
