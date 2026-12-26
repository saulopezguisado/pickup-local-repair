"""Req 19.7 criteria-coverage gate for Stages 0-5.

Requirement 19.7 (requirements.md): every acceptance criterion in Requirements
1-12 and 17 that describes behavior the Engine, Generator, or Simulator can
*observably produce* SHALL be covered by at least one labeled test before Stage
6 begins. The design table ("A criteria-coverage check in Stage 5's gate fails
if any behavioral criterion in Requirements 1-12 and 17 has no labeled test")
places that gate here, in the Stage 5 suite.

Throughout Stages 0-5 every test carries ``@pytest.mark.criteria("x.y", ...)``
tagging the acceptance-criterion ids it validates (the ``criteria`` marker is
registered in ``tests/conftest.py``). This module is the gate that checks the
union of those markers against the full set of criterion ids declared for
Requirements 1-12 and 17 in ``requirements.md``.

How it works
------------
1. :func:`_parse_criteria_ids` reads ``requirements.md``, finds the
   ``### Requirement N:`` sections for N in {1..12, 17}, and collects every
   numbered acceptance-criterion id ``N.k`` from each section's
   ``#### Acceptance Criteria`` list.
2. :func:`_collect_marked_criteria` runs ``pytest --collect-only`` over the
   Stage 0-5 directories in a *subprocess*, loading a tiny inline plugin that
   walks the collected items and dumps every ``criteria`` marker id to a JSON
   file. Collection (not execution) is used so no property test runs and the
   conftest "skip -> fail" hook never fires; a subprocess is used so this gate
   observes exactly what a real ``pytest tests/stage0 ... tests/stage5`` run
   would collect under the pinned pytest (9.0.3), independent of this session's
   already-imported modules.
3. The gate subtracts :data:`EXCLUDED` -- an explicit, commented list of
   criteria that are *not* observable Engine/Generator/Simulator behavior -- and
   fails listing every remaining behavioral criterion that has no labeled test.

This test itself carries ``@pytest.mark.criteria("19.7")``: it is the coverage
gate, so it is the one labeled test for Req 19.7.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

# tests/stage5/this_file -> tests -> project root.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_TESTS_DIR = _PROJECT_ROOT / "tests"
_REQUIREMENTS_MD = (
    _PROJECT_ROOT
    / ".kiro"
    / "specs"
    / "s2-research-engine"
    / "requirements.md"
)

# The Stage 0-5 suite (Stage 6 is out of scope for the pre-Stage-6 gate).
_STAGE_DIRS = [f"tests/stage{n}" for n in range(0, 6)]

# Requirements whose criteria this gate audits (Req 19.7: "Requirements 1-12
# and 17").
_AUDITED_REQUIREMENTS = tuple(list(range(1, 13)) + [17])


# --------------------------------------------------------------------------- #
# Explicit exclusion list (Req 19.7: criteria that are NOT observable
# Engine/Generator/Simulator behavior)
# --------------------------------------------------------------------------- #
#
# Req 19.7 only requires a labeled test for a criterion that "describes behavior
# the Engine, Generator, or Simulator can observably produce ... before Stage 6
# begins". Every id below is deliberately excluded from the Stage 0-5 gate with
# a one-line justification for why it is NOT such a criterion. Each is either a
# requirement on a Stage 6 component (the Experiment_Runner), which does not
# exist until Stage 6 and is out of the Stage 0-5 scope the design places this
# gate in, or a documentation-contingency clause with no engine behavior to
# observe. Nothing that the Engine, Generator, or Simulator can observably
# produce in Stages 0-5 appears here.
EXCLUDED: dict[str, str] = {
    # --- Req 9: Exact_Solver B5 ---------------------------------------- #
    # 9.5: "THE Experiment_Runner SHALL compute the formation gap and quality
    #       gap ... only from results marked exact ...". This governs the
    #       Experiment_Runner (Stage 6), not B5 itself; B5's exact/non-exact
    #       marking (what Stages 0-5 can observe) is covered by 9.4. Out of the
    #       Stage 0-5 scope.
    "9.5": "Experiment_Runner gap-aggregation rule (Stage 6 component), not "
    "Stage 0-5 engine behavior.",
    # 9.9: "IF the Exact_Solver marks a result as failed, THEN THE
    #       Experiment_Runner SHALL write ... to the failures CSV ... and
    #       continue ...". Failures-CSV + continue-on-failure is
    #       Experiment_Runner (Stage 6) behavior; B5's failed marking is
    #       covered by 9.4.
    "9.9": "Experiment_Runner failures-CSV / continue behavior (Stage 6 "
    "component), not Stage 0-5 engine behavior.",
    # --- Req 17: Complexity evidence ----------------------------------- #
    # 17.4: "IF the reduction property in criterion 2 fails ..., THEN THE
    #        Engine documentation SHALL replace the NP-hardness statement with
    #        Option B wording ...". A documentation-contingency clause,
    #        conditioned on 17.2 failing (which it does not -- 17.2 is a passing
    #        labeled property test). There is no engine behavior to observe; the
    #        task 16.1 gate note is the human process that would act on a 17.2
    #        failure.
    "17.4": "Documentation-contingency wording triggered only by a 17.2 "
    "failure; no observable engine behavior.",
    # 17.7: "WHEN the reduction property check ... runs as part of the
    #        Experiment_Runner, THE Experiment_Runner SHALL write a CSV ...".
    #        Experiment_Runner (Stage 6) output; the reduction's correctness
    #        that Stages 0-5 observe is covered by 17.1 and 17.2.
    "17.7": "Experiment_Runner reduction-check CSV output (Stage 6 "
    "component), not Stage 0-5 engine behavior.",
}


# --------------------------------------------------------------------------- #
# Parse the declared criterion ids from requirements.md
# --------------------------------------------------------------------------- #

# "### Requirement 9: Exact solver B5 (CP-SAT)" -> group 1 == "9".
_REQ_HEADER_RE = re.compile(r"^###\s+Requirement\s+(\d+)\s*:", re.MULTILINE)

# A top-level numbered acceptance-criterion item: "9. WHEN ...". Criteria are
# written as a flat numbered list ("1.", "2.", ...) starting in column 0 under
# the "#### Acceptance Criteria" heading. Nested/indented lines (sub-points) do
# not start in column 0 and are therefore not matched as new criteria.
_CRITERION_RE = re.compile(r"^(\d+)\.\s+\S")


def _parse_criteria_ids(md_text: str) -> dict[int, list[int]]:
    """Return ``{requirement_number: [criterion_number, ...]}`` for audited reqs.

    For each ``### Requirement N:`` section with N in :data:`_AUDITED_REQUIREMENTS`,
    collect the numbered acceptance-criterion items of its ``#### Acceptance
    Criteria`` block, in order.
    """
    # Locate every requirement header and the span of text until the next one.
    headers = list(_REQ_HEADER_RE.finditer(md_text))
    result: dict[int, list[int]] = {}

    for idx, match in enumerate(headers):
        req_num = int(match.group(1))
        if req_num not in _AUDITED_REQUIREMENTS:
            continue
        start = match.end()
        end = headers[idx + 1].start() if idx + 1 < len(headers) else len(md_text)
        section = md_text[start:end]

        # Restrict to the "#### Acceptance Criteria" block so a stray numbered
        # line in the User Story prose is never mistaken for a criterion.
        ac_match = re.search(r"^####\s+Acceptance Criteria\s*$", section, re.MULTILINE)
        if ac_match is None:
            raise AssertionError(
                f"Requirement {req_num} has no '#### Acceptance Criteria' block "
                f"in {_REQUIREMENTS_MD}"
            )
        block = section[ac_match.end():]

        numbers: list[int] = []
        for line in block.splitlines():
            m = _CRITERION_RE.match(line)
            if m is not None:
                numbers.append(int(m.group(1)))

        if not numbers:
            raise AssertionError(
                f"Requirement {req_num} has an empty Acceptance Criteria list "
                f"in {_REQUIREMENTS_MD}"
            )
        # The list must be the consecutive run 1..k (no gaps / renumbering).
        expected = list(range(1, len(numbers) + 1))
        if numbers != expected:
            raise AssertionError(
                f"Requirement {req_num} criteria are not numbered 1..k "
                f"consecutively: parsed {numbers}"
            )
        result[req_num] = numbers

    missing_reqs = sorted(set(_AUDITED_REQUIREMENTS) - set(result))
    if missing_reqs:
        raise AssertionError(
            f"requirements.md is missing audited Requirement sections: "
            f"{missing_reqs}"
        )
    return result


def _declared_criterion_ids(md_text: str) -> set[str]:
    """Return the set of ``"N.k"`` ids declared for every audited requirement."""
    by_req = _parse_criteria_ids(md_text)
    return {
        f"{req}.{k}"
        for req, numbers in by_req.items()
        for k in numbers
    }


# --------------------------------------------------------------------------- #
# Collect the criteria markers actually used across Stages 0-5
# --------------------------------------------------------------------------- #

# A pytest plugin, written to a temp file and loaded with ``-p`` in the
# collection subprocess. It walks every collected item and dumps the union of
# ``criteria`` marker arguments to the JSON path named by ``$CRIT_COVERAGE_OUT``.
_COLLECT_PLUGIN_SRC = """
import json
import os


def pytest_collection_modifyitems(config, items):
    ids = set()
    for item in items:
        for marker in item.iter_markers(name="criteria"):
            for arg in marker.args:
                ids.add(str(arg))
    out_path = os.environ["CRIT_COVERAGE_OUT"]
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(sorted(ids), handle)
"""


def _collect_marked_criteria() -> set[str]:
    """Collect every ``criteria`` marker id used across the Stage 0-5 suite.

    Runs ``pytest --collect-only`` in a subprocess so the result reflects a real
    gate collection under the pinned pytest, not this session's import state.
    Uses ``--collect-only`` (no test is executed, so the conftest skip->fail
    hook never fires) and ``-p no:cacheprovider`` to keep the run hermetic.
    """
    with tempfile.TemporaryDirectory() as tmp:
        plugin_path = Path(tmp) / "_criteria_collect_plugin.py"
        plugin_path.write_text(_COLLECT_PLUGIN_SRC, encoding="utf-8")
        out_path = Path(tmp) / "collected.json"

        env = {
            **_subprocess_env(),
            "CRIT_COVERAGE_OUT": str(out_path),
            # Prepend the temp dir so ``-p`` can import the plugin by name.
            "PYTHONPATH": str(tmp)
            + (
                (":" + _subprocess_env().get("PYTHONPATH", ""))
                if _subprocess_env().get("PYTHONPATH")
                else ""
            ),
        }

        cmd = [
            sys.executable,
            "-m",
            "pytest",
            *_STAGE_DIRS,
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "_criteria_collect_plugin",
        ]
        completed = subprocess.run(
            cmd,
            cwd=str(_PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0 or not out_path.is_file():
            raise AssertionError(
                "Collection subprocess for the Req 19.7 coverage gate failed "
                f"(exit {completed.returncode}).\n"
                f"command: {' '.join(cmd)}\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )
        return set(json.loads(out_path.read_text(encoding="utf-8")))


def _subprocess_env() -> dict[str, str]:
    """Return the current environment for the collection subprocess."""
    import os

    return dict(os.environ)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _sort_key(cid: str) -> tuple[int, int]:
    req, crit = cid.split(".")
    return (int(req), int(crit))


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #

@pytest.mark.criteria("19.7")
def test_every_behavioral_criterion_has_a_labeled_test() -> None:
    """Fail listing every behavioral criterion of Req 1-12 and 17 with no test.

    Covered := criteria carried by at least one ``@pytest.mark.criteria`` across
    Stages 0-5. Excluded := the explicit, commented :data:`EXCLUDED` list of
    non-behavioral criteria. The gate fails if any declared criterion is neither
    covered nor excluded (Req 19.7).
    """
    md_text = _REQUIREMENTS_MD.read_text(encoding="utf-8")
    declared = _declared_criterion_ids(md_text)

    # Sanity: every exclusion must name a real declared criterion, so the list
    # can never silently drift away from requirements.md.
    unknown_exclusions = sorted(set(EXCLUDED) - declared, key=_sort_key)
    assert not unknown_exclusions, (
        "EXCLUDED names criteria that do not exist in Requirements 1-12/17 of "
        f"requirements.md: {unknown_exclusions}. Fix the exclusion list."
    )

    covered = _collect_marked_criteria()

    # Behavioral criteria that must have a labeled test = declared - excluded.
    behavioral = declared - set(EXCLUDED)
    uncovered = sorted(behavioral - covered, key=_sort_key)

    assert not uncovered, (
        "Req 19.7 coverage gate: the following behavioral acceptance criteria "
        "of Requirements 1-12 and 17 have no labeled @pytest.mark.criteria test "
        "in Stages 0-5, and are not on the justified EXCLUDED list:\n  "
        + "\n  ".join(uncovered)
        + "\n\nAdd a labeled test (or, only if the criterion is genuinely not "
        "observable Engine/Generator/Simulator behavior, add it to EXCLUDED "
        "with a justification)."
    )
