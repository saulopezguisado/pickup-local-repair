"""The S10 claims ledger (R13, R18.9, R18.10, R19.5, R12.11, R16.12, R20.7; design Property 25).

One row per reported number. A row is built from a :class:`Claim` and is refused (``ClaimRefused``) when

* its run is not ``complete``, or its source CSV or the Manifest of that CSV is missing, belongs to
  another run or is outside the run folder (R18.4, R19.5),
* it has no row filter, or is derived without a numerator and a denominator (R18.10),
* it comes from a smoke, pilot, diagnostic or reproduction run and is presented as evidence for a final
  Cell (R20.7, R15.6),
* its text uses ``robust``, ``scalable``, ``faster`` or ``better`` without naming a Cell and a measured
  value (R13.6),
* its text states equivalence or no effect (R13.5),
* its text says that more seeds repair a shortfall (R12.11),
* its text changes, replaces or strengthens a v4 claim (R13.4),
* it is an order-change claim without the paired differences and BCa intervals of R11.8 (R13.8).

Labels (R13.1 to R13.3, R16.12): ``development`` for smoke, pilot and diagnostic runs,
``reproduction check`` for a reproduction run, ``exploratory`` for a final number,
``exploratory, reliable comparison`` only when the claim carries ``reliable = True`` (R12.1),
``descriptive`` when the claim is marked descriptive, and ``post hoc`` (with the date in ``added_date``)
for a final number made by a script that S10_Amendment_V2 does not record.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import pandas as pd

from evaluation.manifest import manifest_path_for
from evaluation.s10.outputs import EVIDENCE_LABELS, OutputWriter

__all__ = [
    "LEDGER_COLUMNS",
    "BANNED_WORDS",
    "Claim",
    "ClaimRefused",
    "check_text",
    "label_for",
    "make_row",
    "build_ledger",
    "write_ledger",
    "claims_from_tables",
    "LEDGER_PATH",
]

LEDGER_PATH = "reports/claims_ledger.csv"

LEDGER_COLUMNS: tuple[str, ...] = (
    "claim_id",
    "paper_location",
    "value",
    "config_id",
    "method",
    "seed_range",
    "source_csv",
    "source_manifest",
    "row_filter",
    "formula",
    "numerator",
    "denominator",
    "claim_type",
    "evidence_label",
    "reliability_flag",
    "run_id",
    "added_date",
)

BANNED_WORDS: tuple[str, ...] = ("robust", "scalable", "faster", "better")
_BANNED_RE = re.compile(r"\b(robust\w*|scalab\w*|faster|better)\b", re.IGNORECASE)
_CELL_RE = re.compile(r"\bS10_[A-Z0-9_]+\b")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?%?(?![A-Za-z0-9_])")
_EQUIVALENCE_RE = re.compile(
    r"\bequivalen\w*|\bno\s+(?:significant\s+|real\s+|meaningful\s+)?(?:effect|difference|impact)\b"
    r"|\bnot\s+(?:significantly\s+)?different\b|\bdoes\s+not\s+differ\b|\bindistinguishable\b"
    r"|\bunaffected\b|\bthe\s+same\s+as\b|\bcomparable\s+to\b",
    re.IGNORECASE,
)
_MORE_SEEDS_RE = re.compile(
    r"\b(?:more|additional|extra|further)\s+(?:seeds?|replications?|extension\s+seeds?)\b.{0,80}"
    r"\b(?:repair\w*|fix\w*|clos\w*|cure\w*|remed\w*|resolv\w*|mak\w+\s+up|compensat\w*)\b"
    r"|\b(?:repair\w*|fix\w*|clos\w*|cure\w*|remed\w*|resolv\w*)\b.{0,80}"
    r"\b(?:more|additional|extra|further)\s+(?:seeds?|replications?|extension\s+seeds?)\b",
    re.IGNORECASE,
)
_V4_RE = re.compile(
    r"\bv4\b.{0,80}\b(?:chang\w*|replac\w*|strengthen\w*|overturn\w*|supersed\w*|confirm\w*|revis\w*|"
    r"contradict\w*|prov\w*|establish\w*)\b"
    r"|\b(?:chang\w*|replac\w*|strengthen\w*|overturn\w*|supersed\w*|confirm\w*|revis\w*|contradict\w*)\b"
    r".{0,80}\bv4\b",
    re.IGNORECASE,
)

_DEVELOPMENT_RUNS = ("smoke", "pilot", "diagnostic")


class ClaimRefused(ValueError):
    """A ledger row was refused; ``reasons`` lists the rule codes."""

    def __init__(self, claim_id: str, reasons: Sequence[str]) -> None:
        self.claim_id = claim_id
        self.reasons = tuple(reasons)
        super().__init__(f"claim {claim_id!r} refused: " + "; ".join(self.reasons))


@dataclass(frozen=True)
class Claim:
    """A number the report or paper will state, before any check."""

    claim_id: str
    value: Any
    source_csv: Path
    row_filter: str
    run_type: str
    config_id: str = ""
    method: str = ""
    seed_range: str = ""
    formula: str = ""
    numerator: Any = None
    denominator: Any = None
    claim_type: str = "measured"  # measured | derived | order_change
    reliable: Optional[bool] = None  # None: not applicable; True only when R12.1 holds
    descriptive: bool = False
    script: str = ""  # repo-relative path of the script that made the number
    text: str = ""
    paper_location: str = ""
    presented_as: str = ""  # "final_cell_result" when the number is offered as final evidence
    added_date: str = ""


def _blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() == ""


def check_text(text: str) -> list[str]:
    """Rule codes broken by a claim text (R13.4 to R13.6, R12.11). Empty list when it is clean."""
    problems: list[str] = []
    if not text:
        return problems
    # Cell ids contain digits (S10_P050); a measured value is a number outside the Cell names.
    if _BANNED_RE.search(text) and not (_CELL_RE.search(text) and _NUMBER_RE.search(_CELL_RE.sub("", text))):
        problems.append("R13.6: robust, scalable, faster or better without Cell names and measured values")
    if _EQUIVALENCE_RE.search(text):
        problems.append("R13.5: claim of equivalence or no effect")
    if _MORE_SEEDS_RE.search(text):
        problems.append("R12.11: claim that more seeds repair a shortfall")
    if _V4_RE.search(text):
        problems.append("R13.4: claim that changes, replaces or strengthens a v4 claim")
    return problems


def label_for(claim: Claim, *, v2_scripts: Optional[Iterable[str]]) -> str:
    """The Evidence_Label of a claim (Property 25)."""
    if claim.run_type in _DEVELOPMENT_RUNS:
        return "development"
    if claim.run_type == "repro":
        return "reproduction check"
    if claim.run_type != "final":
        raise ClaimRefused(claim.claim_id, [f"unknown run type {claim.run_type!r}"])
    if _blank(claim.script) or v2_scripts is None:
        raise ClaimRefused(
            claim.claim_id,
            ["R16.12: a final number needs the script that made it and the script list of S10_Amendment_V2"],
        )
    if claim.script not in set(v2_scripts):
        return "post hoc"
    if claim.descriptive:
        return "descriptive"
    if claim.reliable is True:
        return "exploratory, reliable comparison"
    return "exploratory"


def _run_json(run_dir: Path) -> Mapping[str, Any]:
    path = run_dir / "run.json"
    if not path.is_file():
        raise ClaimRefused("", [f"run folder {run_dir} has no run.json"])
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest_problems(source: Path, run_dir: Path, run_id: str) -> tuple[Optional[Path], list[str]]:
    problems: list[str] = []
    try:
        resolved = source.resolve()
        resolved.relative_to(run_dir.resolve())
    except (OSError, ValueError):
        return None, [f"R18.4: source file {source} is not inside the run folder"]
    if not resolved.is_file():
        return None, [f"R18.4: source file {source} does not exist"]
    manifest = manifest_path_for(resolved)
    if not manifest.is_file():
        return None, [f"R18.4: {resolved.name} has no Manifest"]
    try:
        content = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return manifest, [f"R18.4: Manifest {manifest.name} cannot be read"]
    if str(content.get("run_id", "")) != run_id:
        problems.append(f"R19.5: Manifest {manifest.name} names run {content.get('run_id')!r}, not {run_id!r}")
    return manifest, problems


def make_row(
    claim: Claim,
    run_dir: str | Path,
    *,
    v2_scripts: Optional[Iterable[str]],
    today: Optional[str] = None,
) -> dict[str, Any]:
    """The ledger row of one claim, or ``ClaimRefused``."""
    run_dir = Path(run_dir)
    reasons: list[str] = []
    run = _run_json(run_dir)
    run_id = str(run.get("run_id", ""))
    if run.get("status") != "complete":
        reasons.append(f"R19.5: run {run_id!r} has status {run.get('status')!r}, not complete")
    if str(run.get("run_type", "")) != claim.run_type:
        reasons.append(f"claim says run type {claim.run_type!r}; the run folder is {run.get('run_type')!r}")
    manifest, manifest_problems = _manifest_problems(Path(claim.source_csv), run_dir, run_id)
    reasons.extend(manifest_problems)
    if _blank(claim.row_filter):
        reasons.append("R19.5: no row filter")
    if _blank(claim.value):
        reasons.append("no value")
    if claim.claim_type not in {"measured", "derived", "order_change"}:
        reasons.append(f"unknown claim type {claim.claim_type!r}")
    if claim.claim_type == "derived" and (_blank(claim.numerator) or _blank(claim.denominator)):
        reasons.append("R18.10: a derived value needs its numerator and denominator")
    if claim.claim_type == "order_change":
        needs = "BCa" in claim.formula and "paired" in claim.formula
        if not needs or not claim.descriptive:
            reasons.append("R13.8: an order change is descriptive and cites the paired differences and BCa intervals")
    if claim.presented_as == "final_cell_result" and claim.run_type != "final":
        reasons.append("R20.7/R15.6: a development, diagnostic or reproduction run is not evidence for a final Cell")
    reasons.extend(check_text(claim.text))
    label = ""
    try:
        label = label_for(claim, v2_scripts=v2_scripts)
    except ClaimRefused as exc:
        reasons.extend(exc.reasons)
    if label and label not in EVIDENCE_LABELS:
        reasons.append(f"unknown Evidence_Label {label!r}")
    added = claim.added_date or (today or date.today().isoformat())
    if label == "post hoc" and _blank(added):
        reasons.append("R13.3: a post hoc number carries the date it was added")
    if reasons:
        raise ClaimRefused(claim.claim_id, reasons)
    if claim.reliable is True:
        flag = "reliable comparison"
    elif claim.reliable is False:
        flag = "not a reliable comparison"
    else:
        flag = "not applicable"
    return {
        "claim_id": claim.claim_id,
        "paper_location": claim.paper_location,
        "value": claim.value,
        "config_id": claim.config_id,
        "method": claim.method,
        "seed_range": claim.seed_range,
        "source_csv": str(claim.source_csv),
        "source_manifest": str(manifest),
        "row_filter": claim.row_filter,
        "formula": claim.formula,
        "numerator": claim.numerator,
        "denominator": claim.denominator,
        "claim_type": claim.claim_type,
        "evidence_label": label,
        "reliability_flag": flag,
        "run_id": run_id,
        "added_date": added,
    }


def build_ledger(
    claims: Iterable[Claim],
    run_dir: str | Path,
    *,
    v2_scripts: Optional[Iterable[str]],
    today: Optional[str] = None,
    strict: bool = True,
) -> tuple[list[dict[str, Any]], list[ClaimRefused]]:
    """Rows for every claim. ``strict`` raises one ``ClaimRefused`` naming every refused claim."""
    scripts = None if v2_scripts is None else set(v2_scripts)
    rows: list[dict[str, Any]] = []
    refused: list[ClaimRefused] = []
    seen: set[str] = set()
    for claim in claims:
        try:
            if claim.claim_id in seen:
                raise ClaimRefused(claim.claim_id, ["duplicate claim id"])
            rows.append(make_row(claim, run_dir, v2_scripts=scripts, today=today))
            seen.add(claim.claim_id)
        except ClaimRefused as exc:
            refused.append(ClaimRefused(claim.claim_id, exc.reasons))
    if refused and strict:
        raise ClaimRefused(
            "; ".join(r.claim_id for r in refused[:5]) + (" ..." if len(refused) > 5 else ""),
            [f"{r.claim_id}: {' | '.join(r.reasons)}" for r in refused[:10]],
        )
    return rows, refused


def write_ledger(
    writer: OutputWriter,
    rows: Sequence[Mapping[str, Any]],
    *,
    sources: Sequence[Path] = (),
    run_type: str = "final",
    relative_path: str = LEDGER_PATH,
) -> Path:
    """Write ``claims_ledger.csv`` with its Manifest. The ledger itself is ``descriptive``."""
    label = "development" if run_type in _DEVELOPMENT_RUNS else ("reproduction check" if run_type == "repro" else "descriptive")
    return writer.write_csv(
        relative_path,
        list(rows),
        list(LEDGER_COLUMNS),
        sources=list(sources),
        row_filter="every number the S10 report states, one row each",
        derivation="evaluation/s10/analysis/claims.py: rows built from the analysis tables of this run",
        evidence_label=label,
    )


# ---------------------------------------------------------------------------------------
# Claims generated from the analysis tables
# ---------------------------------------------------------------------------------------

_FINAL_SEEDS = "1700-1899"
_EXTENDED_SEEDS = "1700-1899 and the Extension_Seeds recorded in S10_Amendment_V2"
_ANALYZE = "evaluation/s10/analysis/analyze.py"
_TABLES = "evaluation/s10/analysis/tables.py"

#: One entry per table: value columns, derived columns ``{value: (numerator, denominator)}``, the key
#: columns the row filter is built from, and the script that wrote the table.
TABLE_SPECS: tuple[Mapping[str, Any], ...] = (
    {
        "file": "s10_summary.csv",
        "values": ("mean_per_seed_recovery", "pooled_recovery", "churn_per_restored_game", "runtime_s_mean", "formation_rate_t0_mean"),
        "derived": {
            "pooled_recovery": ("total_restored_games", "total_lost_games"),
            "churn_per_restored_game": ("churn_total_sum", "total_restored_games"),
        },
        "keys": ("config_id", "method"),
        "script": _ANALYZE,
        "seeds": _FINAL_SEEDS,
    },
    {
        "file": "s10_reliability.csv",
        "values": ("n_defined", "n_raw", "n_lost_game_seeds"),
        "derived": {},
        "keys": ("config_id", "method"),
        "script": _ANALYZE,
        "seeds": _FINAL_SEEDS,
    },
    {
        "file": "s10_family_stats.csv",
        "values": ("mean_diff", "p_holm", "p_uncorrected", "ci_low", "ci_high"),
        "derived": {},
        "keys": ("config_id", "method_pair", "metric"),
        "script": _ANALYZE,
        "seeds": _FINAL_SEEDS,
        "reliable_col": "reliable_comparison",
    },
    {
        "file": "s10_change_from_baseline.csv",
        "values": ("mean_diff", "ci_low", "ci_high", "p_uncorrected"),
        "derived": {},
        "keys": ("config_id", "method", "metric"),
        "script": _ANALYZE,
        "seeds": _FINAL_SEEDS,
        "descriptive": True,
    },
    {
        "file": "s10_reading_rules.csv",
        "values": ("label",),
        "derived": {},
        "keys": ("config_id", "rule", "pair", "analysis"),
        "script": _ANALYZE,
        "seeds": _FINAL_SEEDS,
    },
    {
        "file": "s10_timing.csv",
        "values": (),
        "derived": {},
        "keys": ("config_id", "method"),
        "script": _ANALYZE,
        "seeds": _FINAL_SEEDS,
        "all_numeric": True,
        "descriptive": True,
    },
    {
        "file": "s10_overlaps.csv",
        "values": ("mean_same_pitch_overlap_pairs", "max_same_pitch_overlap_pairs"),
        "derived": {},
        "keys": ("config_id",),
        "script": _TABLES,
        "seeds": _FINAL_SEEDS,
        "descriptive": True,
    },
    {
        "file": "s10_arrivals_cancellations.csv",
        "values": (
            "mean_expected_arrivals",
            "mean_realised_arrivals",
            "mean_arrivals_per_initial_player",
            "mean_realised_cancellations",
            "mean_accepted_cancellations",
            "mean_shock_added_cancellations",
        ),
        "derived": {},
        "keys": ("config_id",),
        "script": _TABLES,
        "seeds": _FINAL_SEEDS,
        "descriptive": True,
    },
    {
        "file": "s10_eligibility_network.csv",
        "values": ("mean_eligible_edges_initial", "mean_diff_vs_baseline", "ci_low", "ci_high", "mean_distance_binding_share"),
        "derived": {},
        "keys": ("config_id",),
        "script": _TABLES,
        "seeds": _FINAL_SEEDS,
        "descriptive": True,
    },
    {
        "file": "s10_rolling_solver_status.csv",
        "values": ("solves_optimal", "solves_feasible", "solves_failed"),
        "derived": {},
        "keys": ("config_id", "method"),
        "script": _TABLES,
        "seeds": _FINAL_SEEDS,
        "descriptive": True,
    },
    {
        "file": "s10_counters.csv",
        "values": ("total",),
        "derived": {},
        "keys": ("config_id", "method", "counter"),
        "script": _TABLES,
        "seeds": _FINAL_SEEDS,
        "descriptive": True,
    },
)


def _filter_text(row: Mapping[str, Any], keys: Sequence[str]) -> str:
    parts = [f"{k} == {str(row[k])!r}" for k in keys if k in row and not _blank(row[k])]
    return " and ".join(parts)


def _clean(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return int(value)
    return value


def claims_from_tables(
    run_dir: str | Path,
    *,
    run_type: str = "final",
    analysis_dir: str = "analysis",
    specs: Sequence[Mapping[str, Any]] = TABLE_SPECS,
) -> list[Claim]:
    """One :class:`Claim` per reported number of the analysis tables that exist in the run folder."""
    run_dir = Path(run_dir)
    claims: list[Claim] = []
    for spec in specs:
        path = run_dir / analysis_dir / spec["file"]
        if not path.is_file():
            continue
        frame = pd.read_csv(path, low_memory=False)
        keys = tuple(k for k in spec["keys"] if k in frame.columns)
        values = tuple(spec["values"])
        if spec.get("all_numeric"):
            values = tuple(
                c for c in frame.columns if c not in keys and pd.api.types.is_numeric_dtype(frame[c]) and c != "n_planned"
            )
        for index, row in frame.iterrows():
            record = row.to_dict()
            for column in values:
                if column not in record or _blank(record[column]):
                    continue
                num_den = spec["derived"].get(column)
                reliable: Optional[bool] = None
                if "reliable_col" in spec and spec["reliable_col"] in record and not _blank(record[spec["reliable_col"]]):
                    reliable = str(record[spec["reliable_col"]]).strip().lower() in {"true", "1", "yes"}
                value = _clean(record[column])
                method = str(record.get("method", record.get("method_pair", "")) or "")
                claims.append(
                    Claim(
                        claim_id=f"{Path(spec['file']).stem}.{column}.{index}",
                        value=value,
                        source_csv=path,
                        row_filter=_filter_text(record, keys) + f"; column {column}",
                        run_type=run_type,
                        config_id=str(record.get("config_id", "") or ""),
                        method="" if method == "nan" else method,
                        seed_range=spec["seeds"],
                        formula=(f"{num_den[0]} / {num_den[1]}" if num_den else f"column {column} of {spec['file']}"),
                        numerator=_clean(record.get(num_den[0])) if num_den else None,
                        denominator=_clean(record.get(num_den[1])) if num_den else None,
                        claim_type="derived" if num_den else "measured",
                        reliable=reliable,
                        descriptive=bool(spec.get("descriptive", False)),
                        script=spec["script"] if run_type == "final" else "",
                        text=f"{record.get('config_id', '')} {column} = {value}",
                    )
                )
    return claims
