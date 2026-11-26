import sys
import json

from ask1 import load, num, analyse as score_rows
from ask5 import analyse as factor_analyse
from ask2 import setup


def explain(path, a, b):
    header, rows = load(path)
    _, scored = score_rows(path, [a, b])
    better = "a" if scored[0][1] == a else "b"
    info = {n: (g, p) for _, n, g, p in scored}
    goals, _ = setup(header)

    def raw(n, i):
        r = rows[n]
        return r[i] if i < len(r) else "?"

    reasons = []
    seen = set()

    def add(i):
        if i in seen:
            return
        va, vb = raw(a, i), raw(b, i)
        if va != vb:
            seen.add(i)
            reasons.append({"column": header[i], "a": va, "b": vb})

    for i in goals:
        add(i)
    try:
        _, res = factor_analyse(path)
    except Exception:
        res = []
    for item in res:
        name = item[1]
        if name in header:
            add(header.index(name))
    if len(reasons) < 3:
        for name in ["LOC_method", "CYCLO_method", "ATFD_method", "FANOUT_method",
                     "MAXNESTING_method", "NOLV_method", "CFNAMM_method"]:
            if name in header:
                add(header.index(name))
    return header, better, info, reasons[:6]


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, better, info, reasons = explain(sys.argv[1], a, b)
    win, lose = (a, b) if better == "a" else (b, a)
    print(f"Row {win} ({better}) is the stronger smell candidate than row {lose}.")
    print(f"Smells flagged: row {a}={int(info[a][0])}, row {b}={int(info[b][0])}; "
          f"complexity/coupling score: row {a}={info[a][1]:.3f}, row {b}={info[b][1]:.3f}.")
    print("What differs, and what the author can act on:")
    for r in reasons:
        print(f"  {r['column']}: row {a} = {r['a']}, row {b} = {r['b']}")
    print("Actions: split long methods into smaller ones, reduce branching and "
          "nesting, and reduce access to foreign data (ATFD/FANOUT) by moving "
          "logic to the class that owns the data.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
