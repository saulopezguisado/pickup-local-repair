"""Design-named S9 recovery dispatch module (R11.13).

The implementation lives in :mod:`engine.methods.s9_recovery`; this module is
the canonical design import path used by the Simulator adapter.  It re-exports
the same mapping and :func:`resolve_handler` function object, so both module
names have one behavior and cannot drift.
"""

from __future__ import annotations

from engine.methods.s9_recovery import (
    RECOVERY_HANDLER_TARGETS,
    S9_COMBINED_HANDLER_IDS,
    S9_RECOVERY_COMBINED_IDS,
    S9_RECOVERY_DYNAMIC_RULES,
    S9_RECOVERY_HANDLER_TARGETS,
    dispatch,
    handler_argument_for,
    is_recovery_combined_id,
    resolve_handler,
)

__all__ = [
    "S9_RECOVERY_HANDLER_TARGETS",
    "RECOVERY_HANDLER_TARGETS",
    "S9_COMBINED_HANDLER_IDS",
    "S9_RECOVERY_COMBINED_IDS",
    "S9_RECOVERY_DYNAMIC_RULES",
    "is_recovery_combined_id",
    "handler_argument_for",
    "resolve_handler",
    "dispatch",
]