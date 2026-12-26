"""S10 task 6: the stream-building timing check on Fixture_Seeds (A2, D14; R2.5, R6.22)."""
from __future__ import annotations

import csv
import json

import pytest

from evaluation import simulator as sim
from evaluation.manifest import manifest_path_for
from evaluation.s10 import constants as C
from evaluation.s10 import stream_timing_check as T


@pytest.mark.criteria("S10-R6.22", "S10-R2.5", "S10-R18.3")
def test_check_writes_timings_for_each_arrival_mode_with_a_manifest_and_runs_no_method(tmp_path, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("the stream-timing check must not run a method")

    monkeypatch.setattr(sim, "run", forbidden)
    dev, res = tmp_path / "dev", tmp_path / "res"
    path = T.run_check(seeds=(0, 1, 2), development_root=dev, results_root=res, utc="20990101T000000Z")
    assert path == dev / "codechecks" / "stream_timing_20990101T000000Z" / "stream_build_timing.csv"
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0]) == T.COLUMNS and len(rows) == 3 * 3
    by_mode: dict[str, list[float]] = {}
    for r in rows:
        assert 0 <= int(r["seed"]) <= 999
        by_mode.setdefault(r["arrival_mode"], []).append(float(r["stream_build_s"]))
    assert set(by_mode) == {"constant", "peak_hour", "bursty"}
    assert all(t > 0 for ts in by_mode.values() for t in ts)
    assert {r["stream_builder"] for r in rows} == {"frozen", "s10_peak_hour", "s10_bursty"}
    manifest = json.loads(manifest_path_for(path).read_text(encoding="utf-8"))
    assert manifest["evidence_label"] == "development" and manifest["seeds"] == [0, 1, 2]
    assert "no method run" in manifest["row_filter"]


@pytest.mark.criteria("S10-R2.5")
@pytest.mark.parametrize("bad", [1300, 1700, 1000, -1])
def test_check_refuses_any_seed_outside_the_fixture_range(tmp_path, bad):
    with pytest.raises(ValueError, match="Fixture_Seeds"):
        T.run_check(seeds=(0, bad), development_root=tmp_path / "d", results_root=tmp_path / "r")
    assert not (tmp_path / "d").exists()
    assert C.FIXTURE_SEED_RANGE == (0, 999)
