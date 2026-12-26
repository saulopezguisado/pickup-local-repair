"""Design-named S9 adapter regression module (task 13).

The complete adapter and v3 golden-fixture tests are authored in
``test_dispatch_adapter.py`` (the task-13 execution name).  This module
re-exports them so the design's canonical test path and both stage gates
collect the same checks without maintaining two divergent copies.
"""

from tests.s9.test_dispatch_adapter import *  # noqa: F401,F403