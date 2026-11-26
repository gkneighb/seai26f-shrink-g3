import sys, json
from ezr import Tbl, csv, rounded


def load(file):
    return Tbl(csv(file))


def explain(tbl, a, b, top=5):
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    names = tbl.cols.names
    ys = [c.name for c in tbl.cols.y]
    print("row a=%d disty=%s | row b=%d disty=%s" % (a, rounded(da, 3), b, rounded(db, 3)))
    print("goals (higher is smellier): " + ", ".join(
        "%s a=%s b=%s" % (n, ra[names.index(n)], rb[names.index(n)]) for n in ys))
    print("Row %s is the more smelly method." % better)
    diffs = []
    for c in tbl.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        diffs.append((c.dist(va, vb), c, va, vb))
    diffs.sort(key=lambda t: -t[0])
    reasons = []
    hi, lo = (ra, rb) if better == "a" else (rb, ra)
    print("Biggest differences between the two methods (flagged one first):")
    for d, c, va, vb in diffs[:top]:
        reasons.append({"column": c.name, "a": va, "b": vb})
        print("  %s: a=%s b=%s (normalized gap %s)" % (c.name, va, vb, rounded(d, 2)))
    print("Act on these columns: reduce them in the flagged method toward the "
          "values seen in the cleaner one.")
    return {"better": better, "reasons": reasons}


def main(argv):
    tbl = load(argv[1])
    a, b = int(argv[2]), int(argv[3])
    out = explain(tbl, a, b)
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv)
