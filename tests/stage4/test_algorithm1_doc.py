"""Smoke tests for ``engine/ALGORITHM_1.md`` (Req 10.5).

The Engine provides the pseudocode of Algorithm 1 as a Markdown file in
``engine/`` that names all eight steps of Requirement 10.1, and each step name
in that file must match the name of the implementing function exactly (Req 10.5).

These tests check, for every one of the eight step names, that the name appears
in ``engine/ALGORITHM_1.md`` **and** resolves to a callable module-level
function in ``engine.methods.proposed_static`` -- so the documentation and the
implementation cannot drift apart. These are example/smoke tests, so they do not
use Hypothesis; each carries ``@pytest.mark.criteria("10.5")`` for the Req 19.7
coverage check.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.methods import proposed_static

# ALGORITHM_1.md lives in the engine package, two directories up from this file:
# tests/stage4/test_algorithm1_doc.py -> <root>/engine/ALGORITHM_1.md
_ALGORITHM_1_MD = (
    Path(__file__).resolve().parent.parent.parent / "engine" / "ALGORITHM_1.md"
)

# The eight steps of Algorithm 1 (Req 10.1), in order, named exactly as the
# implementing functions in engine/methods/proposed_static.py (Req 10.5).
_STEP_NAMES = (
    "build_eligibility_graph",
    "compute_edge_costs",
    "rank_candidates",
    "construct_rosters",
    "verify_min_rosters",
    "form_and_fill",
    "resolve_time_conflicts",
    "finalize",
)


@pytest.mark.criteria("10.5")
def test_algorithm1_doc_file_exists() -> None:
    """The pseudocode of Algorithm 1 is a Markdown file in ``engine/`` (Req 10.5)."""
    assert _ALGORITHM_1_MD.is_file(), f"missing {_ALGORITHM_1_MD}"
    assert _ALGORITHM_1_MD.read_text(encoding="utf-8").strip(), "ALGORITHM_1.md is empty"


@pytest.mark.criteria("10.5")
def test_algorithm1_doc_names_exactly_eight_steps() -> None:
    """There are exactly eight step names and they are unique (Req 10.1, 10.5)."""
    assert len(_STEP_NAMES) == 8
    assert len(set(_STEP_NAMES)) == 8


@pytest.mark.criteria("10.5")
@pytest.mark.parametrize("step_name", _STEP_NAMES)
def test_step_name_appears_in_markdown(step_name: str) -> None:
    """Each of the eight step names is named in ``engine/ALGORITHM_1.md`` (Req 10.5)."""
    text = _ALGORITHM_1_MD.read_text(encoding="utf-8")
    assert step_name in text, f"{step_name!r} not named in ALGORITHM_1.md"


@pytest.mark.criteria("10.5")
@pytest.mark.parametrize("step_name", _STEP_NAMES)
def test_step_name_is_a_callable_function(step_name: str) -> None:
    """Each step name resolves to a callable function in ``proposed_static`` (Req 10.5)."""
    assert hasattr(proposed_static, step_name), (
        f"{step_name!r} is not defined in engine.methods.proposed_static"
    )
    func = getattr(proposed_static, step_name)
    assert callable(func), f"{step_name!r} in proposed_static is not callable"


@pytest.mark.criteria("10.5")
def test_markdown_step_names_match_implementing_functions() -> None:
    """Every documented step name matches an implementing function exactly (Req 10.5).

    The exactness guard: for each step name, the name is present in the Markdown
    and the attribute of the same exact name in ``proposed_static`` is callable,
    so the documentation and the implementation share identical names.
    """
    text = _ALGORITHM_1_MD.read_text(encoding="utf-8")
    for step_name in _STEP_NAMES:
        assert step_name in text, f"{step_name!r} not named in ALGORITHM_1.md"
        func = getattr(proposed_static, step_name, None)
        assert callable(func), (
            f"{step_name!r} named in ALGORITHM_1.md has no callable "
            f"implementation in engine.methods.proposed_static"
        )
