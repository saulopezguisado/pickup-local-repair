"""S9 combined recovery-id dispatch to unchanged Proposed dynamic handlers.

The registry resolves the *static* phase of every ``S9-Recovery-*`` combined
id.  The Simulator resolves the *dynamic* phase.  Before S9, its
``_resolve_handler`` accepted only the v3 baseline rules and ``Proposed`` (or a
``Proposed-`` prefixed id), so an ``S9-Recovery-*`` id fell through to the
unknown-method error even though its static target was registered.

This module is the narrow call-time adapter required by R11.13.  It maps each
S9 combined id to the argument passed to the unchanged
:func:`engine.methods.proposed_dynamic.make_dynamic_handler`:

* ``S9-Recovery-Main``              -> ``"Proposed"``
* ``S9-Recovery-no_recovery``       -> ``"Proposed-no_recovery"``
* ``S9-Recovery-no_arrival_repair`` -> ``"Proposed-no_arrival_repair"``
* ``S9-Recovery-NER``               -> ``"Proposed-NER"``
* ``S9-Recovery-GR``                -> ``"Proposed-GR"``
* ``S9-Recovery-BLR``               -> ``"Proposed-BLR"``

No handler code is copied or changed.  NER, GR, BLR, pending-set handling,
donor rules, arrival repair, and churn accounting remain the unchanged v3
implementation.

Task 17 extends the single mapping in two ways:

* every development ``S9D-Recovery-*`` id maps to the *same* factory value as
  its final counterpart, so a development/final pair cannot drift to different
  dynamic semantics;
* the three mechanism competitors map to ``"competitor:<spec>"`` values that
  :func:`resolve_handler` hands to
  :func:`engine.methods.s9_recovery_competitors.make_competitor_handler`
  (``LQ-Greedy``, ``CPSAT``, ``Rolling``, and the nine fixed-H/Delta grid
  specs ``Rolling-H<H>-D<Delta>``).

Every id outside this mapping returns ``None`` so the Simulator's v3 branches
stay byte-identical, including its rejection of static-only S9 ids (which have
no streaming handler).  Ramjattan ids are deliberately absent (excluded in
task 15).

The module imports only engine internals.  It does not import the Simulator,
the S9 runner, SimPy, a database, or a web framework.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, Optional

from engine.methods import proposed_dynamic
from engine.methods.registry import (
    S9_DEVELOPMENT_RECOVERY_IDS,
    S9_RECOVERY_COMPETITOR_IDS,
    S9_ROLLING_GRID_IDS,
)

__all__ = [
    "COMPETITOR_VALUE_PREFIX",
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

#: Prefix of a mapping value that selects a mechanism-competitor factory.
COMPETITOR_VALUE_PREFIX = "competitor:"

#: The six legacy combined ids -> unchanged Proposed dynamic-handler argument.
_PROPOSED_ARGUMENTS: dict[str, str] = {
    "S9-Recovery-Main": "Proposed",
    "S9-Recovery-no_recovery": "Proposed-no_recovery",
    "S9-Recovery-no_arrival_repair": "Proposed-no_arrival_repair",
    "S9-Recovery-NER": "Proposed-NER",
    "S9-Recovery-GR": "Proposed-GR",
    "S9-Recovery-BLR": "Proposed-BLR",
}


def _build_targets() -> dict[str, str]:
    targets: dict[str, str] = dict(_PROPOSED_ARGUMENTS)
    # Final competitors.
    for method_id in S9_RECOVERY_COMPETITOR_IDS:
        targets[method_id] = COMPETITOR_VALUE_PREFIX + method_id[len("S9-Recovery-"):]
    # Development counterparts share the final counterpart's factory value.
    for method_id in S9_DEVELOPMENT_RECOVERY_IDS:
        final_id = "S9-Recovery-" + method_id[len("S9D-Recovery-"):]
        targets[method_id] = targets[final_id]
    # Fixed-H/Delta rolling grid factories (development only).
    for method_id in S9_ROLLING_GRID_IDS:
        targets[method_id] = COMPETITOR_VALUE_PREFIX + method_id[len("S9D-Recovery-"):]
    return targets


#: Every final and development combined id -> its dynamic handler factory value.
S9_RECOVERY_HANDLER_TARGETS: Mapping[str, str] = MappingProxyType(_build_targets())

# Compatibility spellings used by callers/tests.
RECOVERY_HANDLER_TARGETS = S9_RECOVERY_HANDLER_TARGETS
S9_RECOVERY_DYNAMIC_RULES = S9_RECOVERY_HANDLER_TARGETS

#: The six combined ids in design-table order.  A tuple keeps the set stable
#: and duplicate-free while the mapping remains the single source of truth.
S9_COMBINED_HANDLER_IDS: tuple[str, ...] = tuple(
    S9_RECOVERY_HANDLER_TARGETS.keys()
)
S9_RECOVERY_COMBINED_IDS = S9_COMBINED_HANDLER_IDS


def is_recovery_combined_id(method_id: object) -> bool:
    """Return True only for ids in :data:`S9_RECOVERY_HANDLER_TARGETS`."""
    return isinstance(method_id, str) and method_id in S9_RECOVERY_HANDLER_TARGETS


def handler_argument_for(method_id: object) -> Optional[str]:
    """Return the handler factory value for ``method_id``.

    A plain value is the argument of the unchanged Proposed handler factory; a
    ``"competitor:<spec>"`` value selects a mechanism competitor.  ``None``
    means "not an S9 combined id", which tells the Simulator to keep executing
    its unchanged v3 dispatch branches.
    """
    if not isinstance(method_id, str):
        return None
    return S9_RECOVERY_HANDLER_TARGETS.get(method_id)


def resolve_handler(method_id: str, config):
    """Return the dynamic handler for an S9 combined id.

    Proposed-based ids (final and ``S9D-``) return the unchanged Proposed
    handler; competitor ids return a competitor handler (built lazily so the
    solver stack is only imported when a competitor is used).  Returns ``None``
    for every other id, leaving v3 Simulator dispatch intact.  The handler is
    built at call time so the current Config is the single source of flags.
    A rolling id whose H/Delta are not selected raises
    :class:`~engine.methods.s9_recovery_competitors.RollingNotSelectedError`.
    """
    argument = handler_argument_for(method_id)
    if argument is None:
        return None
    if argument.startswith(COMPETITOR_VALUE_PREFIX):
        from engine.methods import s9_recovery_competitors

        return s9_recovery_competitors.make_competitor_handler(
            method_id, argument[len(COMPETITOR_VALUE_PREFIX):], config
        )
    return proposed_dynamic.make_dynamic_handler(argument, config)


# Short alias used by the Simulator adapter and callers.
dispatch = resolve_handler