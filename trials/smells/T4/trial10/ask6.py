import sys
import json

from ask1 import load, num
from ask2 import GOALS
from ask4 import heuristic
from ask5 import analyse


def label_score(header, row):
    tot = 0.0
    known = False
    for g in GOALS:
        if g in header:
            j = header.index(g)
            v = num(row[j]) if j < len(row) else float("nan")
            if v == v:
                tot += v
                known = True
    return tot if known else None


def explain(path, a, b):
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    ra, rb = rows[a], rows[b]
    sa, sb = label_score(header, ra), label_score(header, rb)
    heur = heuristic(header, [ra, rb])
    if sa is not None and sb is not None and sa != sb:
        better = "a" if sa > sb else "b"
        basis = f"known smell labels (a={sa:g}, b={sb:g})"
    else:
        better = "a" if heur[0] >= heur[1] else "b"
        basis = f"size/complexity/coupling heuristic (a={heur[0]:.2f}, b={heur[1]:.2f})"

    _, res = analyse(path)

    def get(r, h):
        i = idx[h]
        return r[i] if i < len(r) else "?"

    reasons = []
    for gain, h, s in res:
        va, vb = get(ra, h), get(rb, h)
        if va != vb:
            reasons.append({"column": h, "a": va, "b": vb})
        if len(reasons) >= 5:
            break
    return better, basis, reasons


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, basis, reasons = explain(path, a, b)
    print(f"Comparing row {a} (a) and row {b} (b): row {a if better == 'a' else b} "
          f"is the stronger smell candidate, based on {basis}.")
    print("Metrics that differ most, ranked by how well they separate smelly from clean methods:")
    for r in reasons:
        print(f"- {r['column']}: a={r['a']}, b={r['b']}")
    print("To act: reduce the metrics above (length, complexity, nesting, foreign data access) "
          "in the flagged method, e.g. by extracting helper methods.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
