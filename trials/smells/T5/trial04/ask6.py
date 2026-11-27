import sys, json
from ezr import Tbl, csv, thing, the


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def explain(path, ra, rb):
    raw = raw_rows(path)
    header, rawdata = raw[0], raw[1:]
    tbl = Tbl(csv(path))
    a, b = tbl.rows[ra], tbl.rows[rb]
    da, db = tbl.disty(a), tbl.disty(b)
    better = "a" if da <= db else "b"
    win, lose = (a, b) if better == "a" else (b, a)

    diffs = []
    for c in tbl.cols.x:
        if a[c.at] != b[c.at]:
            diffs.append((c.dist(a[c.at], b[c.at]), c))
    diffs.sort(key=lambda p: -p[0])
    top = diffs[:5]

    ys = tbl.cols.y
    print("Row %d (a): %s" % (ra, ", ".join("%s=%s" % (y.name, rawdata[ra][y.at]) for y in ys)))
    print("Row %d (b): %s" % (rb, ", ".join("%s=%s" % (y.name, rawdata[rb][y.at]) for y in ys)))
    print("Distance to heaven (lower is better): a=%.3f b=%.3f" % (da, db))
    print("Row %s is the smellier-free-to-act-on winner by the goals (%s is better)." % (better, better))
    print("The columns below differ most between the two methods; "
          "change these to move the flagged method toward the better one:")
    reasons = []
    for d, c in top:
        va, vb = rawdata[ra][c.at], rawdata[rb][c.at]
        print("  %s: a=%s b=%s (normalised gap %.2f)" % (c.name, va, vb, d))
        reasons.append({"column": c.name, "a": va, "b": vb})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main(argv):
    path = argv[1]
    ra = int(argv[2]) if len(argv) > 2 else 0
    rb = int(argv[3]) if len(argv) > 3 else 1
    explain(path, ra, rb)


if __name__ == "__main__":
    main(sys.argv)
