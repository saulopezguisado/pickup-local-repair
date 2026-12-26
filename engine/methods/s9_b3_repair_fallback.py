"""S9 development fallback alias to the unchanged V3_B3_repair method.

This module deliberately contains no matching logic.  It re-exports the exact
unchanged :func:`engine.methods.b3_repair.match` callable (and its ``core``)
under the S9 registry namespace so the fallback id ``S9-B3-repair`` satisfies
the new-module requirement while remaining the existing B3-repair heuristic.

No rule, assignment, or counter is changed here.  Identity with V3_B3_repair is
therefore structural, not a re-implementation that could drift.
"""

from __future__ import annotations

from engine.methods import b3_repair

__all__ = ["METHOD_ID", "RESOLVED_METHOD_ID", "match", "core"]

#: The S9 id is a wrapper label; the underlying/resolved method is B3-repair.
METHOD_ID = "S9-B3-repair"
RESOLVED_METHOD_ID = "B3-repair"

#: Structural aliases: no wrapper, no copied code, no behavioral change.
core = b3_repair.core
match = b3_repair.match