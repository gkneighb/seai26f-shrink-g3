import sys, json
from ezr import csv, Tbl, huge


def safe_d(t, r):
    try:
        return t.disty(r)
    except Exception:
        return huge


def main(path, a, b):
    t = Tbl(csv(path))
    names = t.cols.names
    ra, rb = t.rows[a], t.rows[b]
    da, db = safe_d(t, ra), safe_d(t, rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    print("Row a=%d distance-to-heaven %.3f; row b=%d %.3f (lower = smellier)"
          % (a, da, b, db))
    for g in t.cols.y:
        print("  %s: a=%s b=%s" % (g.name, ra[g.at], rb[g.at]))
    print("Row %s is the one flagged as smellier." % better)
    diffs = []
    for c in t.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        try:
            gap = c.dist(va, vb)
        except Exception:
            gap = 0
        diffs.append((-gap, c.at, c))
    diffs.sort(key=lambda z: (z[0], z[1]))
    top = diffs[:6]
    print("Metrics that differ most between the two methods:")
    reasons = []
    for _, _, c in top:
        va, vb = ra[c.at], rb[c.at]
        print("  %s: a=%s b=%s (smellier row has %s)"
              % (c.name, va, vb, win[c.at]))
        reasons.append({"column": c.name, "a": va, "b": vb})
    print("To act: reduce the flagged method's size, complexity, nesting and "
          "foreign-data access toward the values in the other row.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
