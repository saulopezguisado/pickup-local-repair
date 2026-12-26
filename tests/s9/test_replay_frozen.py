"""Design-named frozen-game replay tests (task 13).

The complete effective-replay, donor-audit, and publication-gate tests are
authored in ``test_recovery_replay.py`` (the task-13 execution name).  This
module re-exports them so the design's canonical test path and the recovery
stage gate collect the same checks without maintaining two divergent copies.
"""

from tests.s9.test_recovery_replay import *  # noqa: F401,F403