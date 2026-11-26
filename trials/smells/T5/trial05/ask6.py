import sys, json
from ezr import Tbl, csv, Num


def load(file):
    return Tbl(csv(file))


def explain(file, a, b, k=5):
    t = load(file)
    ra, rb = t.rows[a], t.rows[b]
    da, db = t.disty(ra), t.disty(rb)
    better = "a" if da <= db else "b"
    ys = t.cols.y
    print("Row a (%d): d2h=%.3f  " % (a, da) +
          " ".join("%s=%s" % (y.name, ra[y.at]) for y in ys))
    print("Row b (%d): d2h=%.3f  " % (b, db) +
          " ".join("%s=%s" % (y.name, rb[y.at]) for y in ys))
    print("Row %s is the better one (lower distance to heaven = more smelly)." % better)
    diffs = []
    for c in t.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        diffs.append((c.dist(va, vb), c.name, va, vb))
    diffs.sort(key=lambda d: -d[0])
    top = diffs[:k]
    print("Columns that differ most between the two methods:")
    for d, n, va, vb in top:
        print("  %s: a=%s b=%s (gap %.2f)" % (n, va, vb, d))
    reasons = [{"column": n, "a": va, "b": vb} for _, n, va, vb in top]
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    file = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    explain(file, a, b)


if __name__ == "__main__":
    main()
