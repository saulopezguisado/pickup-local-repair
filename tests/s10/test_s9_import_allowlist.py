"""S10 task 1: S9 import allow-list (design P3) and S10 path rules.

Covers R1.1 (S10 calls v3 and S9 code only by import, and only the safe names),
R1.2 (new source only under S10 roots), R1.3 (no code under the output roots) and
R1.5 (no S10 source names ``docs/`` or ``README.md`` as a write target).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from evaluation.s10 import constants as C

S9 = "evaluation.s9"

#: Design P3 "Safe to import and call". ``"*"`` allows every name of the module;
#: a name ending in ``*`` is a prefix rule (``EXIT_*``).
ALLOWED: dict[str, set[str]] = {
    "runner": {
        "run_one_worker",
        "_WorkerOutcome",
        "S9WorkerResult",
        "build_s9_raw_row",
        "method_role_for",
        "method_version_for",
        "method_code_sha256",
        "resolved_method_id_for",
        "dynamic_rule_for",
        "competitor_mechanism_for",
        "_competitor_module",
        "_rolling_parameters_for",
        "_build_exp_instance",
        "EXIT_*",
        "D38_STOP_THRESHOLD",
        "load_s9_config",
        "resolve_cells",
    },
    "recovery_audit": {"*"},
    "seed_guard": {"expand_seed_spec", "canonical_seed_list", "seed_set_hash"},
    "freeze_guard": {"git_status_entries", "tracked_modifications", "GitStatusEntry"},
    "paths": {
        "resolve_path",
        "is_within",
        "validate_run_id",
        "assert_output_path",
        "atomic_write_text",
        "atomic_write_json",
        "create_run_dir",
    },
    "schemas": {
        "S9_RAW_COLUMNS",
        "S9_FAILURE_COLUMNS",
        "S9_RECOVERY_SOLVER_EVENT_COLUMNS",
    },
    "analyze_static": {"PairSpec", "independent_holm_check", "default_stats_config"},
    "analyze_recovery": {
        "recovery_defined_frame",
        "_recovery_compare_pair",
        "_recovery_stats_row",
        "build_recovery_reliability",
        "build_recovery_summary",
    },
    "test_gates": {"_GateRecorder"},
    "config": {"load_s9_config"},
}

#: Files that may mention ``docs/`` or ``README.md`` as read-only input (none yet).
DOCS_READ_ONLY_FILES: frozenset[str] = frozenset()


def _name_allowed(module: str, name: str | None) -> bool:
    rules = ALLOWED.get(module)
    if rules is None:
        return False
    if name is None or "*" in rules:
        return True
    return any(
        name == r or (r.endswith("*") and name.startswith(r[:-1])) for r in rules
    )


def _dotted(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """Resolve ``a.b.c`` to a full dotted name through import aliases."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    root = aliases.get(node.id, node.id)
    return ".".join([root, *reversed(parts)])


def s9_references(source: str) -> set[str]:
    """Every dotted ``evaluation.s9...`` reference in ``source``."""
    tree = ast.parse(source)
    aliases: dict[str, str] = {}
    refs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.level == 0 and (node.module == S9 or node.module.startswith(S9 + ".")):
                for a in node.names:
                    full = f"{node.module}.{a.name}"
                    aliases[a.asname or a.name] = full
                    refs.add(full)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name == S9 or a.name.startswith(S9 + "."):
                    refs.add(a.name)
                    aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            full = _dotted(node, aliases)
            if full and full.startswith(S9 + "."):
                refs.add(full)
    return refs


def disallowed(refs: set[str]) -> list[str]:
    bad: list[str] = []
    for ref in sorted(refs):
        rest = ref[len(S9) :].lstrip(".")
        if not rest:
            continue  # bare package reference
        parts = rest.split(".")
        module, name = parts[0], (parts[1] if len(parts) > 1 else None)
        if module == "*" or name == "*" or not _name_allowed(module, name):
            bad.append(ref)
    return bad


def _s10_sources() -> list[Path]:
    return sorted((C.REPO_ROOT / "evaluation" / "s10").rglob("*.py"))


@pytest.mark.criteria("S10-R1.1")
def test_s10_uses_only_allow_listed_s9_names() -> None:
    offenders: dict[str, list[str]] = {}
    for path in _s10_sources():
        bad = disallowed(s9_references(path.read_text(encoding="utf-8")))
        if bad:
            offenders[str(path.relative_to(C.REPO_ROOT))] = bad
    assert not offenders, f"S9 names outside the design P3 allow list: {offenders}"


@pytest.mark.criteria("S10-R1.1")
def test_checker_accepts_allowed_and_refuses_others() -> None:
    ok = (
        "from evaluation.s9.runner import run_one_worker, EXIT_GUARD\n"
        "from evaluation.s9 import recovery_audit, seed_guard\n"
        "recovery_audit.anything()\nseed_guard.seed_set_hash([1])\n"
    )
    assert disallowed(s9_references(ok)) == []
    cases = [
        "from evaluation.s9.runner import run_s9_config",
        "from evaluation.s9 import runner\nrunner.S9Runner",
        "import evaluation.s9.amendment_guard as g\ng.require_x",
        "import evaluation.s9.runner\nevaluation.s9.runner.main()",
        "from evaluation.s9.freeze_guard import write_freeze_record",
        "from evaluation.s9.runner import *",
        "from evaluation.s9 import claims",
    ]
    for src in cases:
        assert disallowed(s9_references(src)), src


@pytest.mark.criteria("S10-R1.2", "S10-R1.3")
def test_no_python_files_under_output_roots() -> None:
    for root in (C.DEVELOPMENT_ROOT, C.RESULTS_ROOT):
        if root.exists():
            found = [str(p) for p in root.rglob("*.py")]
            assert not found, f"code under an output root: {found}"


@pytest.mark.criteria("S10-R1.5")
def test_no_s10_source_names_docs_or_readme_as_a_path() -> None:
    offenders: list[str] = []
    for path in _s10_sources():
        rel = str(path.relative_to(C.REPO_ROOT))
        if rel in DOCS_READ_ONLY_FILES:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                v = node.value.replace("\\", "/")
                if v == "docs" or v.startswith("docs/") or v.endswith("README.md") or "/docs/" in v:
                    offenders.append(f"{rel}:{node.lineno}: {node.value!r}")
    assert not offenders, "S10 source names docs/ or README.md:\n" + "\n".join(offenders)
