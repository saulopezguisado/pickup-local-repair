"""V3.A14: the frozen values in PROTOCOL_v3.md section 4b match the configs.

The check is offline. It parses the section 4b table, loads each named config
file with ``tomllib``, and compares the configured key with the frozen value.
No experiment runs and no data file is read.
"""

from __future__ import annotations

import ast
import math
import re
import tomllib
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EVAL = _REPO_ROOT / "evaluation"
_PROTOCOL = _EVAL / "PROTOCOL_v3.md"
_CONFIGS = _EVAL / "configs"
_HEADING = "## 4b. Frozen values (V3.A14, 2026-11-14)"
_COLUMNS = ["Ref", "Config file", "Section", "Key", "Frozen value", "Reason"]
_MIN_ROWS = 60


def _frozen_rows() -> list[dict[str, str]]:
    """Return the section 4b table rows as dicts keyed by column name."""
    assert _PROTOCOL.is_file(), f"protocol file missing: {_PROTOCOL}"
    lines = _PROTOCOL.read_text(encoding="utf-8").splitlines()
    assert _HEADING in lines, f"heading not found in {_PROTOCOL.name}: {_HEADING}"

    table: list[str] = []
    in_section = False
    for line in lines:
        if line.startswith("## "):
            if in_section:
                break
            in_section = line == _HEADING
            continue
        if in_section and line.startswith("|"):
            table.append(line)

    def cells(line: str) -> list[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]

    assert cells(table[0]) == _COLUMNS, f"unexpected header: {table[0]}"
    assert table[1].startswith("|---"), f"missing separator row: {table[1]}"
    rows = []
    for line in table[2:]:
        values = cells(line)
        assert len(values) == len(_COLUMNS), f"row has {len(values)} cells: {line}"
        rows.append(dict(zip(_COLUMNS, values)))
    return rows


_SEGMENT = re.compile(r'^"?(?P<name>[^"\[\]]+?)"?(?P<index>(?:\[\d+\])*)$')


def _walk_key(node, key: str):
    """Walk a dotted key path and return the value it names.

    A segment may end in list indexes (``sizes[0].n_players``,
    ``kickoff_slots[0][1]``), and its name may be wrapped in double quotes
    (``"5v5"``). Dicts are walked by name and lists by index.
    """
    for part in key.split("."):
        match = _SEGMENT.match(part.strip())
        if match is None:
            raise KeyError(key)
        node = node[match.group("name")]
        for index in re.findall(r"\[(\d+)\]", match.group("index")):
            node = node[int(index)]
    return node


def _lookup(config: dict, section: str, key: str):
    """Return the configured value at ``section`` / ``key``.

    ``top level`` is the root table. Any other section is a dotted table path
    such as ``scenario.format_mix``. Brackets in the protocol's section text
    (for example ``[[sizes]]``) are removed before the path is split.
    """
    node = config
    if section != "top level":
        for part in section.replace("[", "").replace("]", "").split("."):
            node = node[part.strip()]
    return _walk_key(node, key)


def _same(configured, frozen) -> bool:
    if isinstance(frozen, list):
        return (
            isinstance(configured, list)
            and len(configured) == len(frozen)
            and all(_same(c, f) for c, f in zip(configured, frozen))
        )
    if isinstance(frozen, float) and isinstance(configured, (int, float)):
        return math.isclose(configured, frozen, rel_tol=1e-12)
    return configured == frozen


@pytest.mark.criteria("13.1", "13.6", "14.2", "15.3", "15.6")
def test_frozen_values_match_configs():
    """Every section 4b row: the config key holds the frozen value."""
    problems: list[str] = []
    loaded: dict[str, dict] = {}
    for row in _frozen_rows():
        ref, file_name = row["Ref"], row["Config file"]
        where = f"{ref} {file_name} [{row['Section']}] {row['Key']}"

        try:
            frozen = ast.literal_eval(row["Frozen value"])
        except (ValueError, SyntaxError, TypeError):
            problems.append(f"{where}: frozen value {row['Frozen value']!r} is not a Python literal")
            continue

        path = _CONFIGS / file_name
        if not path.is_file():
            problems.append(f"{where}: config file missing: {path}")
            continue
        if file_name not in loaded:
            with path.open("rb") as fh:
                loaded[file_name] = tomllib.load(fh)

        try:
            configured = _lookup(loaded[file_name], row["Section"], row["Key"])
        except (KeyError, IndexError, TypeError):
            problems.append(f"{where}: key not found in config")
            continue

        if not _same(configured, frozen):
            problems.append(f"{where}: configured {configured!r} != frozen {frozen!r}")

    assert not problems, "\n".join(problems)


@pytest.mark.criteria("13.1", "13.6", "14.2", "15.3", "15.6")
def test_frozen_table_has_at_least_60_rows():
    """The table is parsed in full, so an empty or mis-parsed table cannot pass."""
    rows = _frozen_rows()
    assert len(rows) >= _MIN_ROWS, f"parsed {len(rows)} rows, expected at least {_MIN_ROWS}"


@pytest.mark.criteria("13.1", "13.6", "14.2", "15.3", "15.6")
def test_no_config_contains_confirm_or_not_fixed():
    """No ``evaluation/configs/*.toml`` file still holds a CONFIRM or NOT FIXED marker."""
    files = sorted(_CONFIGS.glob("*.toml"))
    assert files, f"no config files found in {_CONFIGS}"
    hits = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for marker in ("CONFIRM", "NOT FIXED"):
            if marker in text:
                hits.append(f"{path.name} contains {marker!r}")
    assert not hits, "\n".join(hits)
