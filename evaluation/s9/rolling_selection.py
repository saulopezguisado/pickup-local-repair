"""Rolling H/Delta selection from a tuning run (task 19, R11.24-R11.26).

Applies the approved recovery addendum's ``parameter_selection`` rule exactly:

* eligibility: a grid point is ineligible if any planned tuning replication
  failed or timed out (a ``failures.csv`` row for that method, or a planned
  seed with no raw row) or if it has no defined recovery rate;
* selection metric: ``mean_per_seed_recovery_rate``, the mean of the raw
  ``recovery_rate`` over the seeds where it is defined;
* tie-break, among eligible points only: lower mean ``runtime_s``, then
  smaller H, then smaller Delta.

If every point is ineligible, :func:`select_rolling` returns ``None`` and no
artifact may be written (the addendum's ``all_ineligible_rule``).
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .config import ROLLING_GRID_METHOD_IDS, ROLLING_TUNING_SEEDS

__all__ = [
    "GridPointSummary",
    "summarize_grid_point",
    "summarize_tuning_run",
    "select_rolling",
    "parse_grid_id",
    "RollingAllIneligibleError",
    "write_rolling_selection",
]


class RollingAllIneligibleError(RuntimeError):
    """Every grid point is ineligible: no selection and no artifact."""


def parse_grid_id(method_id: str) -> tuple[int, int]:
    """``S9D-Recovery-Rolling-H<h>-D<d>`` -> ``(h, d)``."""
    if method_id not in ROLLING_GRID_METHOD_IDS:
        raise ValueError(f"{method_id!r} is not a registered rolling grid id")
    tail = method_id.rsplit("-", 2)
    return int(tail[1][1:]), int(tail[2][1:])


def _truthy(value: str) -> bool:
    return str(value).strip().lower() in {"true", "1"}


def _float_or_none(value: str) -> float | None:
    text = str(value).strip()
    if not text:
        return None
    number = float(text)
    return number if math.isfinite(number) else None


@dataclass(frozen=True)
class GridPointSummary:
    method_id: str
    h_minutes: int
    delta_minutes: int
    planned_seeds: tuple[int, ...]
    raw_seeds: tuple[int, ...]
    failed_seeds: tuple[int, ...]
    failure_types: Mapping[str, int]
    missing_seeds: tuple[int, ...]
    defined_rate_seeds: tuple[int, ...]
    mean_per_seed_recovery_rate: float | None
    mean_runtime_s: float | None
    eligible: bool
    ineligibility_reasons: tuple[str, ...] = field(default=())

    def as_dict(self) -> dict:
        return {
            "method_id": self.method_id,
            "h_minutes": self.h_minutes,
            "delta_minutes": self.delta_minutes,
            "planned_seeds": list(self.planned_seeds),
            "raw_rows": len(self.raw_seeds),
            "failed_seeds": list(self.failed_seeds),
            "failure_types": dict(self.failure_types),
            "missing_seeds": list(self.missing_seeds),
            "defined_rate_seeds": len(self.defined_rate_seeds),
            "mean_per_seed_recovery_rate": self.mean_per_seed_recovery_rate,
            "mean_runtime_s": self.mean_runtime_s,
            "eligible": self.eligible,
            "ineligibility_reasons": list(self.ineligibility_reasons),
        }


def summarize_grid_point(
    method_id: str,
    raw_rows: Iterable[Mapping[str, str]],
    failure_rows: Iterable[Mapping[str, str]],
    *,
    planned_seeds: Sequence[int] = ROLLING_TUNING_SEEDS,
) -> GridPointSummary:
    """Eligibility, metric and tie-break inputs for one grid point."""
    h, delta = parse_grid_id(method_id)
    planned = tuple(int(s) for s in planned_seeds)
    raws = [r for r in raw_rows if r.get("method") == method_id]
    fails = [r for r in failure_rows if r.get("method") == method_id]
    raw_seeds = tuple(sorted(int(r["seed"]) for r in raws))
    if len(set(raw_seeds)) != len(raw_seeds):
        raise ValueError(f"{method_id}: duplicate raw rows per seed")
    failed_seeds = tuple(sorted({int(r["seed"]) for r in fails}))
    failure_types: dict[str, int] = {}
    for row in fails:
        key = row.get("failure_type", "")
        failure_types[key] = failure_types.get(key, 0) + 1
    missing = tuple(s for s in planned if s not in set(raw_seeds))
    rates: list[float] = []
    rate_seeds: list[int] = []
    runtimes: list[float] = []
    for row in raws:
        rate = None if _truthy(row.get("recovery_rate_undefined", "")) else _float_or_none(
            row.get("recovery_rate", "")
        )
        if rate is not None:
            rates.append(rate)
            rate_seeds.append(int(row["seed"]))
        runtime = _float_or_none(row.get("runtime_s", ""))
        if runtime is not None:
            runtimes.append(runtime)
    reasons: list[str] = []
    if failed_seeds:
        reasons.append("failed_or_timed_out_replication")
    if missing:
        reasons.append("planned_seed_without_raw_row")
    if not rates:
        reasons.append("no_defined_recovery_rate")
    return GridPointSummary(
        method_id=method_id,
        h_minutes=h,
        delta_minutes=delta,
        planned_seeds=planned,
        raw_seeds=raw_seeds,
        failed_seeds=failed_seeds,
        failure_types=failure_types,
        missing_seeds=missing,
        defined_rate_seeds=tuple(sorted(rate_seeds)),
        mean_per_seed_recovery_rate=(sum(rates) / len(rates)) if rates else None,
        mean_runtime_s=(sum(runtimes) / len(runtimes)) if runtimes else None,
        eligible=not reasons,
        ineligibility_reasons=tuple(reasons),
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def summarize_tuning_run(
    run_dir: str | Path, *, method_ids: Sequence[str] = ROLLING_GRID_METHOD_IDS
) -> list[GridPointSummary]:
    """Summaries for every grid id from one run's output files."""
    run = Path(run_dir)
    raw = _read_csv(run / "recovery" / "s9r_recovery_raw.csv")
    failures = _read_csv(run / "failures.csv")
    return [summarize_grid_point(m, raw, failures) for m in method_ids]


def select_rolling(summaries: Sequence[GridPointSummary]) -> GridPointSummary | None:
    """Highest mean rate among eligible points; ordered tie-break; else None."""
    eligible = [s for s in summaries if s.eligible]
    if not eligible:
        return None
    best_rate = max(s.mean_per_seed_recovery_rate for s in eligible)  # type: ignore[type-var]
    tied = [s for s in eligible if s.mean_per_seed_recovery_rate == best_rate]
    return min(
        tied,
        key=lambda s: (
            s.mean_runtime_s if s.mean_runtime_s is not None else math.inf,
            s.h_minutes,
            s.delta_minutes,
        ),
    )


def write_rolling_selection(
    path: str | Path,
    summaries: Sequence[GridPointSummary],
    *,
    fields: Mapping[str, object],
) -> GridPointSummary:
    """Write ``rolling_selection.json`` for the selected point.

    Raises :class:`RollingAllIneligibleError` before any write when no point
    is eligible. ``fields`` carries the run/config/record bindings; the
    selection itself and the per-grid eligibility come from ``summaries``.
    """
    selected = select_rolling(summaries)
    if selected is None:
        raise RollingAllIneligibleError(
            "every rolling grid point is ineligible; no parameter is selected "
            "and rolling_selection.json is not written"
        )
    artifact = dict(fields)
    artifact["selected_h_minutes"] = selected.h_minutes
    artifact["selected_delta_minutes"] = selected.delta_minutes
    artifact["selected_method_id"] = selected.method_id
    artifact["grid_eligibility"] = [s.as_dict() for s in summaries]
    target = Path(path)
    target.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return selected


def main(argv: Sequence[str] | None = None) -> int:
    """Write ``rolling_selection.json`` from one complete tuning run.

    ``python3 -m evaluation.s9.rolling_selection --run-id <id>
    --addendum-path <path>``. Exit 9 (no write) if every point is ineligible.
    """
    import argparse
    from datetime import datetime, timezone

    from . import paths as s9_paths
    from .amendment_guard import ROLLING_SELECTION_FILENAME, rolling_constants_sha256
    from .config import sha256_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--addendum-path", required=True)
    parser.add_argument("--competitor-module", default="engine/methods/s9_recovery_competitors.py")
    args = parser.parse_args(argv)

    root = s9_paths.REPO_ROOT
    dev = s9_paths.S9_DEVELOPMENT_DIR
    run_dir = dev / "runs" / args.run_id
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("status") != "complete":
        raise SystemExit(f"run {args.run_id} is not complete")
    addendum_file = root / args.addendum_path
    addendum = json.loads(addendum_file.read_text(encoding="utf-8"))
    selection = addendum["parameter_selection"]
    record = addendum["development_selection_record"]
    tuning_path = root / selection["tuning_config_path"]
    summaries = summarize_tuning_run(run_dir)
    chosen = select_rolling(summaries)
    tied = (
        [s.method_id for s in summaries if s.eligible
         and s.mean_per_seed_recovery_rate == chosen.mean_per_seed_recovery_rate]
        if chosen is not None else []
    )
    fields = {
        "grid_runs": [
            {
                "method_id": s.method_id,
                "run_id": run["run_id"],
                "config_id": selection["tuning_config_id"],
                "config_sha256": run["config_sha256"],
                "method_code_sha256": run["method_code_sha256"][s.method_id],
            }
            for s in summaries
        ],
        "tuning_config_id": selection["tuning_config_id"],
        "tuning_config_path": selection["tuning_config_path"],
        "tuning_config_sha256": sha256_file(tuning_path),
        "tuning_seeds": run["seeds"],
        "tuning_run_exit_code": run["exit_code"],
        "selection_metric": selection["selection_metric"],
        "tie_break": list(selection["tie_break"]),
        "eligibility_rule": selection["eligibility_rule"],
        "tied_on_metric": tied,
        "development_selection_record_path": record["path"],
        "development_selection_record_sha256": record["sha256"],
        "recovery_addendum_path": args.addendum_path,
        "recovery_addendum_sha256": sha256_file(addendum_file),
        "competitor_module_path": args.competitor_module,
        "competitor_module_sha256": sha256_file(root / args.competitor_module),
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "development_report_path": selection["rolling_selection_artifact"]["development_report_path"],
        "evidence_status": "development-only",
    }
    if chosen is not None:
        fields["selected_constants_sha256"] = rolling_constants_sha256(
            chosen.h_minutes, chosen.delta_minutes
        )
    try:
        picked = write_rolling_selection(dev / ROLLING_SELECTION_FILENAME, summaries, fields=fields)
    except RollingAllIneligibleError as exc:
        print(str(exc))
        return 9
    print(f"selected {picked.method_id}: H={picked.h_minutes} Delta={picked.delta_minutes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
