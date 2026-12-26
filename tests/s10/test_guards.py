"""S10 task 2: guards, test gate and start-up sequence.

Every git behavior runs in a fixture repository (``helpers/fake_repo.py``). Tests of
the start-up sequence pass a stub gate, so the real gate is never run from a test.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evaluation.s9.freeze_guard import GitStatusEntry
from evaluation.s10 import constants as C
from evaluation.s10.guards import amendments as am
from evaluation.s10.guards import freeze as fr
from evaluation.s10.guards import frozen as fz
from evaluation.s10.guards import paths as s10_paths
from evaluation.s10.guards import seeds as sg
from evaluation.s10.guards import startup as su
from evaluation.s10.guards import test_gate as tg
from tests.s10.helpers import amendments as ah
from tests.s10.helpers.fake_repo import make_fake_repo

PROP = settings(max_examples=100, deadline=None, derandomize=True)

# ----------------------------------------------------------------------------------
# Seed guard
# ----------------------------------------------------------------------------------


@st.composite
def _seed_case(draw):
    run = draw(st.sampled_from(sg.RUN_TYPES))
    n = draw(st.sampled_from(sg.VALID_FINAL_N)) if run == "final" else 200
    expected = list(sg.expected_seed_list(run, final_n=n))
    kind = draw(
        st.sampled_from(
            ["same", "drop", "fixture", "protected", "other", "shuffle", "dup", "other_run", "empty"]
        )
    )
    lst = list(expected)
    if kind == "drop":
        lst.pop(draw(st.integers(0, len(lst) - 1)))
    elif kind == "fixture":
        lst.insert(draw(st.integers(0, len(lst))), draw(st.integers(0, 999)))
    elif kind == "protected":
        lst.append(draw(st.one_of(st.integers(1000, 1299), st.integers(1400, 1699))))
    elif kind == "other":
        lst.append(draw(st.integers(2300, 5000)))
    elif kind == "shuffle":
        lst = draw(st.permutations(expected))
    elif kind == "dup":
        lst.append(lst[draw(st.integers(0, len(lst) - 1))])
    elif kind == "other_run":
        other = draw(st.sampled_from([r for r in sg.RUN_TYPES if r != run]))
        lst = list(sg.expected_seed_list(other))
    elif kind == "empty":
        lst = []
    return run, n, lst


@pytest.mark.criteria("S10-R2.1", "S10-R2.2", "S10-R2.3", "S10-R2.4", "S10-R2.5", "S10-R20.4", "S10-R20.8")
@PROP
@given(case=_seed_case())
def test_property_13_seed_guard_accepts_exactly_the_registered_lists(case) -> None:
    # Feature: s10-robustness-v5, Property 13: Seed guard accepts exactly the registered lists
    run, n, lst = case
    expected = sg.expected_seed_list(run, final_n=n)
    if tuple(lst) == expected:
        assert sg.validate_seed_list(run, lst, final_n=n) == expected
    else:
        with pytest.raises(sg.SeedGuardError):
            sg.validate_seed_list(run, lst, final_n=n)


@pytest.mark.criteria("S10-R2.1", "S10-R2.2", "S10-R20.4", "S10-R20.8")
def test_registered_lists_and_extension_rules() -> None:
    assert sg.expected_seed_list("smoke") == (1300, 1301, 1302)
    assert sg.expected_seed_list("diagnostic") == tuple(range(1300, 1310))
    assert sg.expected_seed_list("pilot") == tuple(range(1300, 1330))
    assert sg.expected_seed_list("repro") == tuple(range(1500, 1510))
    assert sg.expected_seed_list("final") == tuple(range(1700, 1900))
    assert sg.expected_seed_list("final", final_n=250) == tuple(range(1700, 1900)) + tuple(range(1900, 1950))
    assert sg.expected_seed_list("final", final_n=600)[-1] == 2299
    for bad_n in (0, 199, 225, 650, True, "200"):
        with pytest.raises(sg.SeedGuardError):
            sg.expected_seed_list("final", final_n=bad_n)
    with pytest.raises(sg.SeedGuardError):  # Extension_Seeds for a Cell whose N is 200
        sg.validate_seed_list("final", list(range(1700, 1950)), final_n=200)
    with pytest.raises(sg.SeedGuardError):  # 1500 is accepted only in repro
        sg.validate_seed_list("smoke", [1500, 1501, 1502])
    with pytest.raises(sg.SeedGuardError):
        sg.validate_seed_list("pilot", "1300-1329")
    with pytest.raises(sg.SeedGuardError):
        sg.validate_seed_list("smoke", [1300, 1301, True])


@pytest.mark.criteria("S10-R2.12")
def test_cell_lists_and_hashes() -> None:
    lists = {c: sg.expected_seed_list("smoke") for c in C.CELL_IDS}
    out = sg.validate_cell_seed_lists("smoke", lists)
    assert set(out) == set(C.CELL_IDS)
    assert sg.seed_list_hash(out[C.CELL_IDS[0]]) == sg.seed_list_hash([1302, 1301, 1300])
    lists[C.CELL_IDS[3]] = [1300, 1301]
    with pytest.raises(sg.SeedGuardError, match=C.CELL_IDS[3]):
        sg.validate_cell_seed_lists("smoke", lists)
    with pytest.raises(sg.SeedGuardError):
        sg.validate_cell_seed_lists("final", {"S10_BASE": list(C.FINAL_SEEDS)})  # no recorded N


# ----------------------------------------------------------------------------------
# Output paths (Property 14)
# ----------------------------------------------------------------------------------


@pytest.mark.criteria("S10-R1.3", "S10-R18.2")
@PROP
@given(
    base=st.sampled_from(["dev", "res", "out", "root"]),
    parts=st.lists(st.sampled_from(["a", "b", "c", "..", "."]), min_size=1, max_size=4),
)
def test_property_14_output_paths_outside_the_roots_are_refused(base, parts) -> None:
    # Feature: s10-robustness-v5, Property 14: Output paths outside the S10 roots are refused
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        dev, res, out = root / "dev", root / "res", root / "out"
        for d in (dev, res, out):
            d.mkdir()
        start = {"dev": dev, "res": res, "out": out, "root": root}[base]
        target = start.joinpath(*parts[:-1]) / (parts[-1] + ".txt")
        real = Path(os.path.realpath(target))
        allowed = any(_is_under(real, r) for r in (dev, res))
        before = sorted(p for p in root.rglob("*"))
        if allowed:
            written = s10_paths.atomic_write_text(target, "x", development_root=dev, results_root=res)
            assert written.read_text() == "x"
        else:
            with pytest.raises(s10_paths.PathGuardError):
                s10_paths.atomic_write_text(target, "x", development_root=dev, results_root=res)
            assert sorted(p for p in root.rglob("*")) == before


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


@pytest.mark.criteria("S10-R1.3", "S10-R18.2")
def test_symlink_and_source_file_writes_are_refused(tmp_path: Path) -> None:
    dev, res, out = tmp_path / "dev", tmp_path / "res", tmp_path / "out"
    for d in (dev, res, out):
        d.mkdir()
    (dev / "link").symlink_to(out, target_is_directory=True)
    kw = {"development_root": dev, "results_root": res}
    with pytest.raises(s10_paths.PathGuardError):
        s10_paths.atomic_write_text(dev / "link" / "x.txt", "x", **kw)
    assert list(out.iterdir()) == []
    with pytest.raises(s10_paths.PathGuardError):
        s10_paths.atomic_write_text(dev / "tool.py", "x = 1\n", **kw)
    with pytest.raises(s10_paths.PathGuardError):
        s10_paths.atomic_write_json(tmp_path / "evaluation" / "results" / "x.json", {}, **kw)
    run = s10_paths.create_run_dir("r1", **kw)
    assert run == (dev / "runs" / "r1").resolve()
    with pytest.raises(s10_paths.PathGuardError):  # an existing run id is never reused
        s10_paths.create_run_dir("r1", **kw)
    with pytest.raises(s10_paths.PathGuardError):
        s10_paths.create_run_dir("../escape", **kw)
    assert s10_paths.create_run_dir("f1", final=True, **kw) == (res / "runs" / "f1").resolve()


# ----------------------------------------------------------------------------------
# Frozen guard
# ----------------------------------------------------------------------------------


@pytest.mark.criteria("S10-R1.6", "S10-R1.7", "S10-R1.8")
def test_frozen_guard_names_every_differing_path(tmp_path: Path) -> None:
    repo = make_fake_repo(tmp_path / "repo")
    args = (repo.root, repo.frozen_commit, repo.start_commit)
    assert fz.find_differences(*args) == []
    repo.write("engine/core.py", "CORE = 2\n")  # code edit
    repo.write("tests/stage0/test_a.py", "def test_a():\n    assert False\n")  # record edit
    (repo.root / "evaluation" / "runner.py").unlink()  # code deleted
    repo.write("engine/new_module.py", "N = 1\n")
    repo.git("add", "engine/new_module.py")  # tracked, absent at the commit
    repo.write("docs/paper/p.md", "changed\n")  # not a frozen path
    repo.write("evaluation/s10/code.py", "S = 1\n")  # S10 root, excluded
    lines = fz.find_differences(*args)
    text = "\n".join(lines)
    for path in ("engine/core.py", "tests/stage0/test_a.py", "evaluation/runner.py", "engine/new_module.py"):
        assert path in text
    assert "docs/paper" not in text and "evaluation/s10/code.py" not in text
    with pytest.raises(fz.FrozenGuardError) as exc:
        fz.assert_frozen(*args)
    assert len(exc.value.differences) == 4


@pytest.mark.criteria("S10-R1.6", "S10-R1.7", "S10-R1.8")
def test_frozen_guard_deleted_from_index_and_bad_commit(tmp_path: Path) -> None:
    repo = make_fake_repo(tmp_path / "repo")
    repo.git("rm", "-q", "--cached", "engine/core.py")  # still on disk, gone from the index
    (repo.root / "engine" / "core.py").unlink()
    assert any("engine/core.py" in x for x in fz.find_differences(repo.root, repo.frozen_commit, repo.start_commit))
    with pytest.raises(fz.GitUnavailableError):
        fz.find_differences(repo.root, "0" * 40, repo.start_commit)


@pytest.mark.criteria("S10-R1.6", "S10-R1.7", "S10-R1.10")
def test_real_repository_matches_its_frozen_parent() -> None:
    assert fz.find_differences() == []


# ----------------------------------------------------------------------------------
# Freeze guard (Property 15) and the freeze record
# ----------------------------------------------------------------------------------

_RELEVANT = ("engine", "evaluation", "tests", C.SPEC_DIR_REL)
_IGNORED = (
    "evaluation/s9_development",
    "evaluation/results_v4",
    "evaluation/s10_development",
    "evaluation/results_v5",
)
_PREFIXES = (
    "engine", "engine/methods", "evaluation", "evaluation/s10", "evaluation/s10_development",
    "evaluation/s10_development/runs/r1", "evaluation/s10_development2", "evaluation/results_v5",
    "evaluation/results_v4/x", "evaluation/s9_development", "tests", "tests/s10",
    "docs", "docs/handoff", C.SPEC_DIR_REL, ".kiro/specs/other", "notes",
)


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root + "/")


@pytest.mark.criteria("S10-R16.5", "S10-R16.6")
@PROP
@given(
    st.lists(
        st.tuples(
            st.sampled_from([" M", "M ", "MM", "A ", "D ", " D", "??", "??", "??"]),
            st.sampled_from(_PREFIXES),
            st.sampled_from(["f.py", "g.csv", "h"]),
        ),
        max_size=12,
    )
)
def test_property_15_freeze_untracked_path_scoping(raw) -> None:
    # Feature: s10-robustness-v5, Property 15: Freeze untracked-path scoping
    entries = [GitStatusEntry(status=s, path=f"{p}/{n}") for s, p, n in raw]
    expected = set()
    for e in entries:
        if e.status != "??":
            expected.add(e.path)
        elif any(_under(e.path, r) for r in _RELEVANT) and not any(_under(e.path, i) for i in _IGNORED):
            expected.add(e.path)
    got = fr.offending_entries(entries, "/nonexistent/fixture/root")
    assert {line.split(": ", 1)[1] for line in got} == expected
    assert len(got) == len([e for e in entries if e.path in expected])


@pytest.mark.criteria("S10-R16.5", "S10-R16.6")
def test_freeze_clean_check_in_a_fixture_repo(tmp_path: Path, monkeypatch, capsys) -> None:
    repo = make_fake_repo(tmp_path / "repo")
    assert fr.dirty_freeze_entries(repo.root) == []
    repo.write("evaluation/s10_development/runs/x/raw.csv")  # ignored root
    repo.write("evaluation/results_v5/x.csv")
    repo.write("docs/handoff/note.md")  # outside the guarded roots
    assert fr.dirty_freeze_entries(repo.root) == []
    repo.write("docs/paper/p.md", "edited\n")  # tracked change anywhere refuses
    assert any("docs/paper/p.md" in p for p in fr.dirty_freeze_entries(repo.root))
    repo.git("checkout", "--", "docs/paper/p.md")
    repo.write("engine/untracked.py")
    repo.write(f"{C.SPEC_DIR_REL}/draft.md")
    problems = fr.dirty_freeze_entries(repo.root)
    assert {"untracked: engine/untracked.py", f"untracked: {C.SPEC_DIR_REL}/draft.md"} <= set(problems)
    with pytest.raises(fr.DirtyFreezeError):
        fr.assert_clean_for_freeze(repo.root)
    before = repo.status()
    monkeypatch.setattr(C, "REPO_ROOT", repo.root)
    assert fr.main(["check"]) == C.EXIT_GUARD
    out = capsys.readouterr().out
    assert "engine/untracked.py" in out and "REFUSED" in out
    assert repo.status() == before  # the command writes nothing
    assert fr.main(["unexpected"]) == 2


@pytest.mark.criteria("S10-R16.5", "S10-R16.6")
def test_freeze_symlink_cannot_escape_or_hide(tmp_path: Path) -> None:
    repo = make_fake_repo(tmp_path / "repo")
    link = repo.root / "evaluation" / "s10_development" / "sneaky"
    link.parent.mkdir(parents=True)
    link.symlink_to(repo.root / "engine", target_is_directory=True)  # escapes an ignored root
    hidden = repo.root / "docs" / "to_engine"
    hidden.parent.mkdir(parents=True, exist_ok=True)
    hidden.symlink_to(repo.root / "engine", target_is_directory=True)  # outside roots, resolves into one
    problems = fr.offending_entries(
        [GitStatusEntry("??", "evaluation/s10_development/sneaky"), GitStatusEntry("??", "docs/to_engine")],
        repo.root,
    )
    assert problems == [
        "untracked: evaluation/s10_development/sneaky",
        "untracked: docs/to_engine",
    ]


def _build_study(tmp_path: Path):
    fake = make_fake_repo(tmp_path / "repo")
    repo = fake.root
    fake.write(".gitignore", "evaluation/s10_development/\nevaluation/results_v5/\n")
    fake.write("evaluation/s10/__init__.py", "")
    fake.write("evaluation/s10/code.py", "X = 1\n")
    fake.write("evaluation/s10/frozen_parent_digests.json", "{}\n")
    fake.write("evaluation/s10/configs/base.toml", "a = 1\n")
    fake.write("evaluation/s10/analysis/an.py", "A = 1\n")
    spec = repo / C.SPEC_DIR_REL
    v1_sha = ah.write_json(spec / "amendment_s10_v1.json", ah.valid_v1())
    dev = repo / C.DEVELOPMENT_ROOT_REL
    v2 = ah.valid_v2(v1_sha, repo, dev)
    groups = fr.s10_file_hashes(repo)
    v2["s10_code_sha256"], v2["config_sha256"], v2["analysis_script_sha256"] = (
        groups["code"], groups["configs"], groups["analysis"],
    )
    ah.write_json(spec / "amendment_s10_v2.json", v2)
    fake.commit_all("freeze commit C")
    kw = dict(
        repo_root=repo,
        development_root=dev,
        results_root=repo / C.RESULTS_ROOT_REL,
        frozen_commit=fake.frozen_commit,
        start_commit=fake.start_commit,
    )
    return fake, spec, dev, v2, kw


@pytest.mark.criteria("S10-R2.10", "S10-R2.11", "S10-R16.8", "S10-R16.9")
def test_freeze_record_tree_check_and_access_log(tmp_path: Path) -> None:
    fake, spec, dev, v2, kw = _build_study(tmp_path)
    repo = fake.root
    res = repo / C.RESULTS_ROOT_REL
    with pytest.raises(fr.FreezeRecordError, match="R2.10"):  # no record, no final access
        fr.assert_tree_matches_freeze(repo_root=repo)
    with pytest.raises(fr.FreezeRecordError):
        fr.append_final_access("run1", {}, results_root=res, development_root=dev)
    record_path = fr.write_freeze_record(**kw)
    record = fr.load_freeze_record(record_path)
    assert record["code_git_commit"] == fake.git("rev-parse", "HEAD")
    assert record["amendment_v2_sha256"] == am.sha256_path(spec / "amendment_s10_v2.json")
    assert "evaluation/s10/code.py" in record["code_sha256"]
    assert "evaluation/s10/analysis/an.py" in record["analysis_script_sha256"]
    with pytest.raises(s10_paths.PathGuardError):  # never overwritten
        fr.write_freeze_record(**kw)
    assert fr.assert_tree_matches_freeze(repo_root=repo, record_path=record_path)["code_git_commit"]

    # A tracked change elsewhere, committed or not, does not fail the tree check (16.9).
    fake.write("docs/paper/p.md", "edited by another session\n")
    fr.assert_tree_matches_freeze(record_path, repo_root=repo)
    fake.commit_all("docs only")
    fr.assert_tree_matches_freeze(record_path, repo_root=repo)

    log = fr.append_final_access("run1", {"S10_BASE": "ab" * 32}, results_root=res, development_root=dev)
    fr.append_final_access("run2", {"S10_BASE": "ab" * 32}, results_root=res, development_root=dev)
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert [x["run_id"] for x in lines] == ["run1", "run2"]
    assert lines[0]["freeze_record_sha256"] == am.sha256_path(record_path)

    # Post-access changes are refused: S10 code, config, analysis script, V2, frozen parent.
    for rel in ("evaluation/s10/code.py", "evaluation/s10/configs/base.toml",
                "evaluation/s10/analysis/an.py", C.SPEC_DIR_REL + "/amendment_s10_v2.json", "engine/core.py"):
        path = repo / rel
        original = path.read_bytes()
        path.write_bytes(original + b"\n# changed\n")
        with pytest.raises(fr.FreezeRecordError):
            fr.assert_tree_matches_freeze(record_path, repo_root=repo)
        path.write_bytes(original)
    fr.assert_tree_matches_freeze(record_path, repo_root=repo)


@pytest.mark.criteria("S10-R16.4", "S10-R16.5", "S10-R16.6", "S10-R16.7", "S10-R16.13")
def test_freeze_refusals_before_any_record_is_written(tmp_path: Path) -> None:
    fake, spec, dev, v2, kw = _build_study(tmp_path)
    repo = fake.root
    record = Path(kw["results_root"]) / fr.FREEZE_RECORD_FILENAME
    v2_path = spec / "amendment_s10_v2.json"
    good = v2_path.read_bytes()

    def put(data: dict) -> None:
        ah.write_json(v2_path, data)

    put({**v2, "status": "draft"})  # 16.4 unapproved
    with pytest.raises(am.AmendmentError):
        fr.write_freeze_record(**kw)
    bad = dict(v2)
    del bad["git_status_at_freeze_request"]  # 16.7
    put(bad)
    with pytest.raises(am.AmendmentError, match="16.7"):
        fr.write_freeze_record(**kw)
    put(v2)
    dev_file = next(iter(v2["development_file_sha256"]))
    (repo / dev_file).write_text("changed\n")  # 16.13
    with pytest.raises(am.AmendmentError, match="16.13"):
        fr.write_freeze_record(**kw)
    (repo / dev_file).write_text("a,b\n1,2\n")
    put({**v2, "s10_code_sha256": {"evaluation/s10/code.py": "0" * 64}})
    fake.commit_all("v2 with a wrong code hash")
    with pytest.raises(fr.FreezeRecordError):
        fr.write_freeze_record(**kw)
    v2_path.write_bytes(good)
    fake.commit_all("restore")
    fake.write("tests/s10/new_test.py", "x = 1\n")  # untracked in a guarded root
    with pytest.raises(fr.DirtyFreezeError):
        fr.write_freeze_record(**kw)
    (repo / "tests/s10/new_test.py").unlink()
    (repo / "engine" / "core.py").write_text("CORE = 9\n")  # tracked change
    with pytest.raises(fr.DirtyFreezeError):
        fr.write_freeze_record(**kw)
    assert not record.exists()


# ----------------------------------------------------------------------------------
# Amendments: V1 chain and V2
# ----------------------------------------------------------------------------------


def _v1_setup(tmp_path: Path, data: dict | None = None):
    spec, dev = tmp_path / "spec", tmp_path / "dev"
    dev.mkdir(parents=True, exist_ok=True)
    sha = ah.write_json(spec / "amendment_s10_v1.json", data if data is not None else ah.valid_v1())
    return spec, dev, dev / "amendment_v1_lock.json", sha


@pytest.mark.criteria("S10-R15.3", "S10-R16.1", "S10-R16.3")
def test_v1_validation_and_first_lock_entry(tmp_path: Path) -> None:
    spec, dev, lock, sha = _v1_setup(tmp_path)
    state = am.check_v1(spec, lock)
    assert state.first_sha256 == state.head_sha256 == sha
    assert state.needs_lock_write and not lock.exists()  # check_v1 writes nothing
    am.write_v1_lock(state, lock, development_root=dev, results_root=tmp_path / "res")
    written = json.loads(lock.read_text())
    assert written["chain"][0]["sha256"] == sha and len(written["chain"]) == 1
    again = am.check_v1(spec, lock)
    assert not again.needs_lock_write and am.write_v1_lock(again, lock, development_root=dev) is None
    for bad in (
        {**ah.valid_v1(), "status": "draft"},
        {**ah.valid_v1(), "approved_by": "someone"},
        {**ah.valid_v1(), "approval_date": ""},
        {**ah.valid_v1(), "parent_amendment_sha256": {"amendment_freeze.json": am.S9_PARENT_SHA256["amendment_freeze.json"]}},
    ):
        s2, _, l2, _ = _v1_setup(tmp_path / "b", bad)
        with pytest.raises(am.AmendmentError):
            am.check_v1(s2, l2)
    missing = ah.valid_v1()
    del missing["output_roots"]
    s3, _, l3, _ = _v1_setup(tmp_path / "c", missing)
    with pytest.raises(am.AmendmentError, match="output_roots"):
        am.check_v1(s3, l3)
    s4, _, l4, _ = _v1_setup(tmp_path / "d", {**ah.valid_v1(), "approved_by": "Saul"})
    am.check_v1(s4, l4)
    with pytest.raises(am.AmendmentError):
        am.check_v1(tmp_path / "nowhere", tmp_path / "x.json")


@pytest.mark.criteria("S10-R15.3", "S10-R16.3")
def test_v1_changed_after_lock_refuses_every_run(tmp_path: Path) -> None:
    spec, dev, lock, _ = _v1_setup(tmp_path)
    am.write_v1_lock(am.check_v1(spec, lock), lock, development_root=dev)
    changed = ah.valid_v1()
    changed["reliability_threshold"] = 150
    ah.write_json(spec / "amendment_s10_v1.json", changed)
    with pytest.raises(am.AmendmentError, match="R15.3"):
        am.check_v1(spec, lock)


@pytest.mark.criteria("S10-R15.3", "S10-R16.3", "S10-R15.9")
def test_v1_counter_definition_successor_is_accepted_and_chained(tmp_path: Path) -> None:
    spec, dev, lock, sha = _v1_setup(tmp_path)
    am.write_v1_lock(am.check_v1(spec, lock), lock, development_root=dev)
    first_entry = json.loads(lock.read_text())["chain"][0]
    v1 = ah.valid_v1()
    b_sha = ah.write_json(spec / "amendment_s10_v1b.json", ah.successor_of(v1, sha))
    state = am.check_v1(spec, lock)
    assert state.head_sha256 == b_sha and state.first_sha256 == sha
    assert state.head_data["counter_definitions"]["c2"] == "added" and len(state.pending) == 1
    am.write_v1_lock(state, lock, development_root=dev)
    chain = json.loads(lock.read_text())["chain"]
    assert chain[0] == first_entry  # first entry never rewritten
    assert [e["file"] for e in chain] == ["amendment_s10_v1.json", "amendment_s10_v1b.json"]
    assert not am.check_v1(spec, lock).needs_lock_write
    b = ah.successor_of(v1, sha)
    c_sha = ah.write_json(spec / "amendment_s10_v1c.json", {**ah.successor_of(b, b_sha), "counter_definitions": {"c3": "z"}})
    assert am.check_v1(spec, lock).head_sha256 == c_sha


@pytest.mark.criteria("S10-R15.3", "S10-R16.3", "S10-R15.9")
@pytest.mark.parametrize("key", [k for k in ah.valid_v1() if k not in ("counter_definitions", "status", "approved_by", "approval_date")])
def test_v1_successor_changing_any_other_key_is_refused(tmp_path: Path, key: str) -> None:
    spec, dev, lock, sha = _v1_setup(tmp_path)
    mutated = ah.successor_of(ah.valid_v1(), sha)
    mutated[key] = "changed" if key not in mutated else [mutated[key], "changed"]
    ah.write_json(spec / "amendment_s10_v1b.json", mutated)
    with pytest.raises(am.AmendmentError, match="counter_definitions may change"):
        am.check_v1(spec, lock)


@pytest.mark.criteria("S10-R15.3", "S10-R16.3")
def test_v1_successor_other_refusals(tmp_path: Path) -> None:
    spec, dev, lock, sha = _v1_setup(tmp_path)
    v1 = ah.valid_v1()
    cases = {
        "wrong parent": ah.successor_of(v1, "f" * 64),
        "no reason": ah.successor_of(v1, sha, reason=""),
        "not performance independent": ah.successor_of(v1, sha, performance_independent=False),
        "unapproved": ah.successor_of(v1, sha, status="draft"),
        "bad approver": ah.successor_of(v1, sha, approved_by="X"),
        "empty counters": ah.successor_of(v1, sha, counter_definitions={}),
    }
    for label, data in cases.items():
        ah.write_json(spec / "amendment_s10_v1b.json", data)
        with pytest.raises(am.AmendmentError):
            am.check_v1(spec, lock)
    (spec / "amendment_s10_v1b.json").unlink()
    ah.write_json(spec / "amendment_s10_v1d.json", ah.successor_of(v1, sha))  # gap in the letters
    with pytest.raises(am.AmendmentError, match="consecutive"):
        am.check_v1(spec, lock)
    (spec / "amendment_s10_v1d.json").unlink()
    ah.write_json(spec / "amendment_s10_v1_extra.json", v1)
    with pytest.raises(am.AmendmentError, match="unrecognised"):
        am.check_v1(spec, lock)


@pytest.mark.criteria("S10-R16.3")
def test_lock_lists_a_successor_whose_file_is_gone(tmp_path: Path) -> None:
    spec, dev, lock, sha = _v1_setup(tmp_path)
    ah.write_json(spec / "amendment_s10_v1b.json", ah.successor_of(ah.valid_v1(), sha))
    am.write_v1_lock(am.check_v1(spec, lock), lock, development_root=dev)
    (spec / "amendment_s10_v1b.json").unlink()
    with pytest.raises(am.AmendmentError, match="missing"):
        am.check_v1(spec, lock)


def _v2_ctx(tmp_path: Path):
    repo = tmp_path / "repo"
    dev = repo / "evaluation" / "s10_development"
    spec = repo / "spec"
    sha = ah.write_json(spec / "amendment_s10_v1.json", ah.valid_v1())
    state = am.check_v1(spec, dev / "lock.json")
    v2 = ah.valid_v2(sha, repo, dev)
    return repo, dev, state, v2


@pytest.mark.criteria("S10-R16.2", "S10-R16.4", "S10-R8.10", "S10-R16.13")
def test_v2_valid_and_each_refusal(tmp_path: Path) -> None:
    repo, dev, state, v2 = _v2_ctx(tmp_path)
    kw = dict(repo_root=repo, development_root=dev)
    am.validate_v2(v2, state, **kw)
    assert am.timeouts_by_cell(v2)["S10_BASE"] == 300.0

    def refuses(**changes) -> None:
        data = {**v2, **changes}
        data = {k: v for k, v in data.items() if v is not ...}
        with pytest.raises(am.AmendmentError):
            am.validate_v2(data, state, **kw)

    refuses(status="draft")
    refuses(approved_by="nobody")
    refuses(v1_sha256="0" * 64)
    refuses(v1_sha256=...)
    for key in ("cells", "seeds", "reliability_threshold", "cell_families", "reading_rules", "methods_by_cell"):
        refuses(**{key: {"x": 1}})
    refuses(timeouts_by_cell={**v2["timeouts_by_cell"], "S10_BASE": 299})
    refuses(timeouts_by_cell={**v2["timeouts_by_cell"], "S10_BASE": {"B1": 300, "LR": 900}})
    refuses(timeouts_by_cell={**v2["timeouts_by_cell"], "S10_BASE": True})
    refuses(timeouts_by_cell={c: 300 for c in C.CELL_IDS[1:]})
    refuses(timeouts_by_cell={**v2["timeouts_by_cell"], "S10_UNKNOWN": 300})
    refuses(identity_result="fail")
    refuses(repro_result="difference")
    refuses(smoke_run_id="no_such_run")
    refuses(diagnostic_run_id=...)
    refuses(pilot_run_ids=["pilotA"])
    refuses(git_status_at_freeze_request=...)
    refuses(development_file_sha256={})
    refuses(development_file_sha256=...)
    refuses(development_file_sha256={"engine/core.py": "0" * 64})
    ah.make_run(dev, "diag1", status="running")
    with pytest.raises(am.AmendmentError, match="not complete"):
        am.validate_v2(v2, state, **kw)
    ah.make_run(dev, "diag1")
    rel = next(iter(v2["development_file_sha256"]))
    (repo / rel).write_text("tampered\n")
    with pytest.raises(am.AmendmentError, match="16.13"):
        am.validate_v2(v2, state, **kw)


@pytest.mark.criteria("S10-R12.12", "S10-R16.2")
def test_v2_final_seed_counts_and_extension_seeds(tmp_path: Path) -> None:
    repo, dev, state, v2 = _v2_ctx(tmp_path)
    kw = dict(repo_root=repo, development_root=dev)
    ext = {**v2, "n_final_run_seeds_by_cell": {**v2["n_final_run_seeds_by_cell"], "S10_P010": 250},
           "extension_seeds_by_cell": {"S10_P010": list(range(1900, 1950))}}
    am.validate_v2(ext, state, **kw)
    assert am.final_seed_counts(ext)["S10_P010"] == 250
    for bad in (
        {**ext, "extension_seeds_by_cell": {"S10_P010": list(range(1900, 1949))}},
        {**ext, "extension_seeds_by_cell": {}},
        {**v2, "extension_seeds_by_cell": {"S10_P010": [1900]}},  # N = 200 with extension seeds
        {**ext, "n_final_run_seeds_by_cell": {**ext["n_final_run_seeds_by_cell"], "S10_P010": 275}},
        {**ext, "n_final_run_seeds_by_cell": {**ext["n_final_run_seeds_by_cell"], "S10_P010": 650}},
    ):
        with pytest.raises(am.AmendmentError):
            am.validate_v2(bad, state, **kw)


@pytest.mark.criteria("S10-R16.3")
def test_v2_chain_head_must_be_named_after_a_successor(tmp_path: Path) -> None:
    repo, dev, _, v2 = _v2_ctx(tmp_path)
    spec = repo / "spec"
    ah.write_json(spec / "amendment_s10_v1b.json", ah.successor_of(ah.valid_v1(), v2["v1_sha256"]))
    state = am.check_v1(spec, dev / "lock.json")
    with pytest.raises(am.AmendmentError, match="chain head"):
        am.validate_v2(v2, state, repo_root=repo, development_root=dev)
    am.validate_v2({**v2, "v1_chain_head_sha256": state.head_sha256}, state, repo_root=repo, development_root=dev)
    p = tmp_path / "v2.json"
    sha = ah.write_json(p, v2)
    am.check_v2_unchanged(p, sha)
    p.write_text(p.read_text() + " ")
    with pytest.raises(am.AmendmentError):
        am.check_v2_unchanged(p, sha)


# ----------------------------------------------------------------------------------
# Test gate
# ----------------------------------------------------------------------------------


def _fake_main(codes: int, reports=()):
    seen: dict = {}

    def main(args, plugins=()):
        seen["args"] = list(args)
        seen["profile"] = os.environ.get("HYPOTHESIS_PROFILE")
        for r in reports:
            for p in plugins:
                p.pytest_runtest_logreport(SimpleNamespace(**r))
        return codes

    return main, seen


@pytest.mark.criteria("S10-R1.11", "S10-R1.12")
def test_gate_runs_every_suite_with_the_v4_settings_and_reports_each_cause() -> None:
    assert tg.GATE_TESTS[-2:] == ("tests/s9", "tests/s10") and "tests/realgeo" in tg.GATE_TESTS
    assert [t for t in tg.GATE_TESTS if t.startswith("tests/stage")] == [f"tests/stage{i}" for i in range(7)]
    before = os.environ.get("HYPOTHESIS_PROFILE")
    main, seen = _fake_main(0)
    assert tg.run_gate(pytest_main=main).ok
    assert seen["profile"] == "solver" and os.environ.get("HYPOTHESIS_PROFILE") == before
    assert seen["args"][:4] == ["-p", "no:cacheprovider", "-W", "error"]
    assert [Path(a).relative_to(C.REPO_ROOT).as_posix() for a in seen["args"][4:]] == list(tg.GATE_TESTS)

    ok = dict(nodeid="t::a", when="call", skipped=False, failed=False)
    for reports, code, label in (
        ([dict(ok, nodeid="t::f", failed=True)], 1, "failed"),
        ([dict(ok, nodeid="t::e", when="setup", failed=True)], 1, "errors"),
        ([dict(ok, nodeid="t::s", skipped=True)], 0, "skipped"),
        ([ok], 1, "exit code"),
    ):
        main, _ = _fake_main(code, reports)
        result = tg.run_gate(pytest_main=main)
        assert not result.ok and label in result.message
    with pytest.raises(tg.GateFailure):
        tg.require_gate(pytest_main=_fake_main(1)[0])

    def boom(args, plugins=()):
        raise RuntimeError("collection crashed")

    assert not tg.run_gate(pytest_main=boom).ok


@pytest.mark.criteria("S10-R1.12")
def test_gate_has_no_skip_option_and_fails_on_a_missing_suite(tmp_path: Path, monkeypatch, capsys) -> None:
    for flag in ("--skip-tests", "--force", "--no-gate"):
        with pytest.raises(SystemExit) as exc:
            tg.main([flag])
        assert exc.value.code == 2
    result = tg.run_gate(tests_root=tmp_path, pytest_main=_fake_main(0)[0])
    assert not result.ok and result.exit_code == C.EXIT_TEST_GATE and "missing" in result.message
    monkeypatch.setattr(tg, "run_gate", lambda: tg.GateResult(1, failed=("t::x",), message="failed: t::x"))
    assert tg.main([]) == C.EXIT_TEST_GATE
    assert "t::x" in capsys.readouterr().out
    monkeypatch.setattr(tg, "run_gate", lambda: tg.GateResult(0))
    assert tg.main([]) == C.EXIT_OK


# ----------------------------------------------------------------------------------
# Start-up sequence
# ----------------------------------------------------------------------------------


def _ok_gate():
    calls: list[int] = []

    def gate():
        calls.append(1)
        return tg.GateResult(0)

    return gate, calls


@pytest.fixture
def study(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(su.multiprocessing, "set_start_method", lambda *a, **k: None)
    monkeypatch.setattr(su.multiprocessing, "get_start_method", lambda *a, **k: "spawn")
    monkeypatch.setattr(su, "check_rolling", lambda repo_root=None: None)
    fake = make_fake_repo(tmp_path / "repo")
    spec = tmp_path / "spec"
    ah.write_json(spec / "amendment_s10_v1.json", ah.valid_v1())
    dev, res = tmp_path / "dev", tmp_path / "res"
    dev.mkdir()
    res.mkdir()
    gate, calls = _ok_gate()
    kw = dict(
        repo_root=fake.root, spec_dir=spec, lock_path=dev / "lock.json", development_root=dev,
        results_root=res, frozen_commit=fake.frozen_commit, start_commit=fake.start_commit, gate=gate,
    )
    return SimpleNamespace(fake=fake, spec=spec, dev=dev, res=res, kw=kw, calls=calls, tmp=tmp_path)


def _lists(run: str):
    return {c: sg.expected_seed_list(run) for c in C.CELL_IDS}


def _snapshot(root: Path) -> list[str]:
    return sorted(str(p) for p in root.rglob("*") if ".git" not in p.parts)


@pytest.mark.criteria("S10-R1.11", "S10-R15.3")
def test_startup_accepts_a_valid_development_run_and_writes_nothing(study) -> None:
    before = _snapshot(study.tmp)
    result = su.run_startup("smoke", _lists("smoke"), **study.kw)
    assert _snapshot(study.tmp) == before and study.calls == [1]
    assert result.needs_lock_write and set(result.seed_list_sha256) == set(C.CELL_IDS)
    am.write_v1_lock(result.v1_state, study.kw["lock_path"], development_root=study.dev, results_root=study.res)
    again = su.run_startup("repro", _lists("repro"), **study.kw)
    assert not again.needs_lock_write and again.needs_freeze_record is False


def _refused(study, run="smoke", lists=None, code=C.EXIT_GUARD, **over):
    before = _snapshot(study.tmp)
    kw = {**study.kw, **over}
    with pytest.raises(su.StartupRefusal) as exc:
        su.run_startup(run, lists if lists is not None else _lists(run), **kw)
    assert exc.value.exit_code == code
    assert _snapshot(study.tmp) == before  # a refusal leaves no file behind
    return exc.value


@pytest.mark.criteria("S10-R1.6", "S10-R1.7", "S10-R1.8", "S10-R1.11", "S10-R2.3", "S10-R15.3", "S10-R4.3")
def test_startup_refuses_for_each_cause_before_any_write(study, monkeypatch) -> None:
    # frozen difference: every path is printed, the gate never runs
    study.fake.write("engine/core.py", "CORE = 7\n")
    err = _refused(study)
    assert "engine/core.py" in str(err) and study.calls == []
    study.fake.git("checkout", "--", "engine/core.py")

    # seed list
    bad = _lists("smoke")
    bad["S10_BASE"] = [0, 1, 2]
    assert "seed guard" in str(_refused(study, lists=bad)) and study.calls == []
    assert "seed guard" in str(_refused(study, run="pilot", lists=_lists("smoke")))
    # amendment: unapproved V1, then changed V1 after the lock
    ah.write_json(study.spec / "amendment_s10_v1.json", {**ah.valid_v1(), "status": "draft"})
    assert "amendment" in str(_refused(study)) and study.calls == []
    ah.write_json(study.spec / "amendment_s10_v1.json", ah.valid_v1())
    am.write_v1_lock(am.check_v1(study.spec, study.kw["lock_path"]), study.kw["lock_path"], development_root=study.dev)
    ah.write_json(study.spec / "amendment_s10_v1.json", {**ah.valid_v1(), "reliability_threshold": 1})
    assert "R15.3" in str(_refused(study))
    ah.write_json(study.spec / "amendment_s10_v1.json", ah.valid_v1())
    # start method
    monkeypatch.setattr(su.multiprocessing, "get_start_method", lambda *a, **k: "fork")
    assert "spawn" in str(_refused(study))
    monkeypatch.setattr(su.multiprocessing, "get_start_method", lambda *a, **k: "spawn")
    # S9-Static-Main target
    from engine.methods import registry

    original_target = registry._METHOD_TARGETS["S9-Static-Main"]
    monkeypatch.setitem(registry._METHOD_TARGETS, "S9-Static-Main", "engine.methods.s9_pending_freeze:match")
    assert "R4.3" in str(_refused(study))
    monkeypatch.setitem(registry._METHOD_TARGETS, "S9-Static-Main", original_target)
    # not a git repository
    other = study.tmp / "plain"
    other.mkdir()
    study_kw = dict(repo_root=other)
    err = _refused(study, code=C.EXIT_GIT, **study_kw)
    assert "git" in str(err)


@pytest.mark.criteria("S10-R1.11", "S10-R1.12")
def test_startup_gate_failure_is_exit_3_and_comes_after_the_guards(study) -> None:
    def failing():
        study.calls.append(1)
        return tg.GateResult(1, failed=("tests/s10::x",), message="failed: tests/s10::x")

    err = _refused(study, code=C.EXIT_TEST_GATE, gate=failing)
    assert "tests/s10::x" in str(err) and study.calls == [1]
    import inspect

    params = inspect.signature(su.run_startup).parameters
    assert not [p for p in params if "skip" in p or "force" in p or "bypass" in p]


@pytest.mark.criteria("S10-R4.3")
def test_static_main_target_and_rolling_checks_on_the_real_repository(tmp_path: Path, monkeypatch) -> None:
    su.check_static_main_target()
    su.check_rolling()
    from engine.methods import s9_recovery_competitors as comp

    monkeypatch.setattr(comp, "SELECTED_H_MINUTES", 60)
    with pytest.raises(su.StartupRefusal, match="R4.6"):
        su.check_rolling()
    monkeypatch.undo()
    empty = tmp_path / "r"
    (empty / "evaluation" / "s9_development").mkdir(parents=True)
    with pytest.raises(su.StartupRefusal, match="missing"):
        su.check_rolling(empty)
    real = C.REPO_ROOT / su.ROLLING_SELECTION_REL
    (empty / su.ROLLING_SELECTION_REL).write_bytes(real.read_bytes())
    su.check_rolling(empty)
    (empty / su.ROLLING_SELECTION_REL).write_bytes(real.read_bytes() + b" ")
    with pytest.raises(su.StartupRefusal, match="hash differs"):
        su.check_rolling(empty)


@pytest.mark.criteria("S10-R2.10", "S10-R2.11", "S10-R16.9")
def test_startup_for_final_runs_needs_the_freeze_record_and_a_matching_tree(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(su.multiprocessing, "set_start_method", lambda *a, **k: None)
    monkeypatch.setattr(su.multiprocessing, "get_start_method", lambda *a, **k: "spawn")
    monkeypatch.setattr(su, "check_rolling", lambda repo_root=None: None)
    fake, spec, dev, v2, kw = _build_study(tmp_path)
    gate, calls = _ok_gate()
    lists = {c: list(C.FINAL_SEEDS) for c in C.CELL_IDS}
    base = dict(
        repo_root=fake.root, spec_dir=spec, lock_path=dev / "amendment_v1_lock.json", development_root=dev,
        results_root=kw["results_root"], frozen_commit=fake.frozen_commit, start_commit=fake.start_commit, gate=gate,
    )
    with pytest.raises(su.StartupRefusal, match="R2.10"):  # no record: no final access
        su.run_startup("final", lists, **base)
    first = su.run_startup("final", lists, first_final_launch=True, **base)  # clean tree, caller writes the record
    assert first.needs_freeze_record and first.v2_sha256
    fr.write_freeze_record(**kw)
    again = su.run_startup("final", lists, **base)
    assert not again.needs_freeze_record
    with pytest.raises(su.StartupRefusal):  # a final run with a development list
        su.run_startup("final", _lists("pilot"), **base)
    (fake.root / "evaluation/s10/code.py").write_text("X = 2\n")  # S10 code changed after the freeze
    with pytest.raises(su.StartupRefusal, match="no longer matches"):
        su.run_startup("final", lists, **base)
    (fake.root / "evaluation/s10/code.py").write_text("X = 1\n")
    (fake.root / "engine/core.py").write_text("CORE = 3\n")
    with pytest.raises(su.StartupRefusal) as exc:
        su.run_startup("final", lists, **base)
    assert "engine/core.py" in str(exc.value)
    assert calls  # the gate ran in the passing cases only
