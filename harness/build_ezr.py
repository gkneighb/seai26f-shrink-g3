#!/usr/bin/env python3
"""build_ezr.py: merge the homework ports eg0..eg6 into one library file,
harness/ezr.py, the library given to T5 and T6 (BUILD-INSTRUCTIONS.md, step 3).

    python3 harness/build_ezr.py [--homework harness/homework]

Kept: every top-level class, function and constant of eg0/rand.py and
eg1..eg6 (comments and docstrings included), in that order.
Dropped: tests (test_*), demos and their helpers (sides, cutpass, Pool,
overspend, bag, again, tf), settings parsing, main, sync, the EGS tables,
imports and the sys.path chaining. eg7 and eg8 are left out: they contain
near-finished skills.
Renamed: each week's Tbl subclasses the one before, so eg2..eg5's Tbl
become Tbl2..Tbl5 and eg6's stays Tbl; `egN.name` becomes `name`. eg1 and
eg2 both define cells(); eg2's (the one later weeks import) is kept, with
its "beside this script" fallback dropped.
`the`: one settings object at the top, eg6's names and defaults (a superset
of every week's), except budget: the homework's 50 becomes the experiment's
label budget, 12. Settings can be overridden at run time, without editing any
script, by the EZR_SETTINGS environment variable (JSON) or by a file
ezr_settings.json beside ezr.py.

Check the merge with harness/check_ezr.py.
"""
import argparse, ast, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
BUDGET = 12   # the experiment's label budget (PREREG.md); the homework default is 50
OVERRIDE = '''
def _override():
  """Change settings at run time without editing any script: JSON in the
  EZR_SETTINGS environment variable, else in ezr_settings.json beside
  this file. Only names already in `the` are taken."""
  src = os.environ.get("EZR_SETTINGS")
  if src is None:
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ezr_settings.json")
    src = open(f).read() if os.path.exists(f) else "{}"
  for k, v in _json.loads(src).items():
    if hasattr(the, k): setattr(the, k, v)

_override()

'''
DROP = {"main", "sync", "settings", "EGS", "HERE", "the", "sides", "cutpass", "Pool", "overspend",
        "bag", "again", "tf"}
HEADER = '''"""ezr.py: the ezr library as ported in homework eg0..eg6, merged into one
file by harness/build_ezr.py. Do not edit by hand; rebuild instead.

Week by week: rand (eg0); columns Num, Sym (eg1); tables and distances
(eg2); clustering, Tbl3 (eg3); trees, Tbl4 (eg4); active learning, Tbl5
(eg5); statistics and ranking, Tbl (eg6). Settings live in `the`.
"""
import csv as _csv, json as _json, math, os, re, sys
from math import exp, floor, inf, log, sqrt
from types import SimpleNamespace as o

'''


def module_source(path, week):
    src = open(path).read()
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    out, prev_end = [], 0
    body = tree.body
    for k, s in enumerate(body):
        start = s.lineno - 1
        if getattr(s, "decorator_list", None):
            start = min(d.lineno for d in s.decorator_list) - 1
        names = []
        if isinstance(s, (ast.FunctionDef, ast.ClassDef)): names = [s.name]
        elif isinstance(s, ast.Assign):          # x = .., (A, B) = .., Tree.show = .. (not sys.*)
            flat = [e for t in s.targets for e in (t.elts if isinstance(t, ast.Tuple) else [t])]
            names = [e.id if isinstance(e, ast.Name) else ast.unparse(e) for e in flat]
            if any(n.startswith("sys.") for n in names): names = []
        keep = (names and not any(n.startswith("test_") or n in DROP for n in names)
                and not (week == 1 and names == ["cells"]))
        if isinstance(s, ast.Expr) and k == 0: keep = False           # module docstring
        seg = "".join(lines[prev_end:s.end_lineno])
        if keep:
            gap = "".join(lines[prev_end:start])
            comments = "".join(l for l in gap.splitlines(keepends=True) if l.strip().startswith("#"))
            out.append(comments + "".join(lines[start:s.end_lineno]))
        prev_end = s.end_lineno
    text = "\n".join(t.rstrip("\n") + "\n" for t in out)
    text = re.sub(r"\beg([2-5])\.Tbl\b", r"TBL\1", text)        # parent classes first
    if week in (2, 3, 4, 5):
        text = re.sub(r"\bTbl\b", f"Tbl{week}", text)
    text = re.sub(r"\bTBL([2-5])\b", r"Tbl\1", text)
    text = re.sub(r"\beg[0-9]\.(?=[A-Za-z_])", "", text)
    if week == 2:                                                   # cells: no path fallback
        text = text.replace('  if not os.path.exists(file):\n    file = os.path.join(HERE, file)\n', "")
    return text


def settings_of(path):
    doc = ast.get_docstring(ast.parse(open(path).read())) or ""
    return re.findall(r"--(\w+)\s+([^=\n]*?)\s*=\s*(\S+)", doc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--homework", default=os.path.join(HERE, "homework"))
    a = ap.parse_args()
    hw = os.path.abspath(a.homework)
    parts = [HEADER]
    sets = settings_of(os.path.join(hw, "eg6", "eg6.py"))
    lit = lambda v: v if re.fullmatch(r"-?[0-9.]+", v) else repr(v)
    def line(k, why, v):
        if k == "budget":
            v, why = str(BUDGET), f"{why} (the homework's {v}, replaced by the experiment's label budget)"
        return f"  {k}={lit(v)},   # {why}\n"
    parts.append("the = o(\n" + "".join(line(*x) for x in sets) + ")\n" + OVERRIDE)
    sources = [("eg0", os.path.join(hw, "eg0", "rand.py"), 0)] + \
              [(f"eg{n}", os.path.join(hw, f"eg{n}", f"eg{n}.py"), n) for n in range(1, 7)]
    for name, path, week in sources:
        parts.append(f"#{'=' * 70} {name}\n" + module_source(path, week) + "\n")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ezr.py")
    open(out, "w").write("".join(parts))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
