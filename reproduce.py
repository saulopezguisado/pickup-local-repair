"""Reproduce the tables and figures of the paper from the shipped raw results.

  python reproduce.py table 5      recompute one table and compare it with the paper
  python reproduce.py figure 1     redraw a figure
  python reproduce.py all          check every table and number in the paper

No experiment is run. Figures are written to rerun_output/.
"""
import contextlib
import importlib.util
import io
import json
import os
import runpy
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "docs/paper_v6/tools"
# tables with no numbers computed from result files
TEXT_ONLY = {"1": "a comparison of related work, written from the cited papers",
             "A1": "a list of deviations from the plan, written by hand"}


def audit():
    sys.dont_write_bytecode = True
    os.environ.setdefault("AUDIT_OUT", str(Path(tempfile.gettempdir()) / "number_audit_v6.md"))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        g = runpy.run_path(str(TOOLS / "audit_v6.py"), run_name="__main__")
    return g, out.getvalue()


def show(header, rows):
    widths = [max(len(str(r[i])) for r in [header] + rows if i < len(r)) for i in range(len(header))]
    for r in [header, ["-" * w for w in widths]] + rows:
        print(" | ".join(str(c).ljust(w) for c, w in zip(r, widths)))


def table(label):
    if label in TEXT_ONLY:
        print(f"Table {label} is {TEXT_ONLY[label]}; there is nothing to recompute.")
        return 0
    g, _ = audit()
    mapping = json.loads((TOOLS / "table_renumber_map.json").read_text())
    keys = [old for old, new in mapping.items() if new == label] or [label]
    keys = [k for k in keys if k in g["TABS"]]
    if not keys:
        print(f"There is no Table {label} in the paper.")
        return 2
    paper = g["TABS"][keys[0]]
    done = [k for k in keys if k in g["EXPECTED"]]
    bad = [r for r in g["results"] if not r[1] and f"Table {label} " in r[0]]
    bad += [r for r in g["bad_tables"] if r[0] not in bad]
    if done:
        expected, kw = g["EXPECTED"][done[-1]]
        ok, msg = g["cmp_table"](done[-1], expected, **kw)
        skip = kw["skip_cols"]
        rows = []
        for i, e in enumerate(expected):
            p = paper["rows"][i] if i < len(paper["rows"]) else []
            if len(e) == len(paper["header"]):
                rows.append([p[c] if c in skip and c < len(p) else e[c] for c in range(len(e))])
            else:
                rows = None
                break
        if rows is not None:
            print(f"Table {label}, recomputed from the raw result files:\n")
            show(paper["header"], rows)
        else:
            print(f"Table {label} as printed in the paper (its numbers are recomputed and compared):\n")
            show(paper["header"], paper["rows"])
        print(f"\nMatches the paper: {'yes' if ok else 'NO: ' + msg[:600]}")
        return 0 if ok else 1
    print(f"Table {label} as printed in the paper. Its counts are checked against the raw files:\n")
    show(paper["header"], paper["rows"])
    print(f"\nTables that fail the check: {len(g['bad_tables'])}")
    return 0 if not g["bad_tables"] else 1


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def figure(number):
    """Redraw a figure into rerun_output/, leaving every shipped file as it is."""
    sys.dont_write_bytecode = True
    out = ROOT / "rerun_output"
    out.mkdir(exist_ok=True)
    if number == "1":
        m = load(ROOT / "evaluation/results_v4/paper_v4_tradeoff.py")
        m.OUT_TABLE = out / "figure1_values.csv"
        m.OUT_TESTS = out / "figure1_churn_tests.csv"
        m.OUT_PROV = out / "figure1_provenance.json"
        m.OUT_FIG = out / "figure1.png"
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.main()
    else:
        m = load(TOOLS / "s10_figures.py")
        m.OUT = out
        m.runtime()
        (out / "fig_s10_runtime.png").replace(out / "figure2.png")
    print(f"written: rerun_output/figure{number}.png")
    return 0


def main(argv):
    if argv == ["all"]:
        g, out = audit()
        print(f"tables recomputed: {len(g['results'])} checks, {len(g['bad_tables'])} mismatches; "
              f"other numbers: {len(g['checks'])} checks, {len(g['bad_checks'])} failed")
        return 1 if g["bad_tables"] or g["bad_checks"] else 0
    if len(argv) == 2 and argv[0] == "table":
        return table(argv[1].upper())
    if len(argv) == 2 and argv[0] == "figure" and argv[1] in ("1", "2"):
        return figure(argv[1])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
