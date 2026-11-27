import sys, json
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def score(tbl, r):
    if all(isinstance(r[y.at], (int, float)) for y in tbl.cols.y):
        return tbl.disty(r)
    return float("inf")


def explain(tbl, ia, ib, k=5):
    ra, rb = tbl.rows[ia], tbl.rows[ib]
    da, db = score(tbl, ra), score(tbl, rb)
    better = "a" if da <= db else "b"
    gaps = []
    for c in tbl.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        try:
            g = c.dist(va, vb)
        except Exception:
            g = 1
        gaps.append((-g, c.at, c.name, va, vb))
    gaps.sort(key=lambda t: (t[0], t[1]))
    reasons = [{"column": n, "a": va, "b": vb} for _, _, n, va, vb in gaps[:k]]
    return better, da, db, reasons


def main(argv):
    tbl = load(argv[1])
    n = len(tbl.rows)
    ia, ib = int(argv[2]), int(argv[3])
    better, da, db, reasons = explain(tbl, ia, ib)
    gi = [c.at for c in tbl.cols.y]
    names = tbl.cols.names
    for lab, i, d in (("a", ia, da), ("b", ib, db)):
        r = tbl.rows[i]
        goals = ", ".join("%s=%s" % (names[g], r[g]) for g in gi)
        print("row %s (%d): %s, distance to smelly %.3f" % (lab, i, goals, d))
    flagged = ia if better == "a" else ib
    print("Row %s (%d) is the smellier method, so it is the one flagged." % (better, flagged))
    print("Metrics that differ most between the two methods (act on these):")
    for r in reasons:
        print("  %s: a=%s, b=%s" % (r["column"], r["a"], r["b"]))
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv)
