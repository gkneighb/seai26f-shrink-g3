import sys, json
import ezr


def raw_rows(file):
    out = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def explain(file, a, b, top=5):
    raw = raw_rows(file)
    header, raws = raw[0], raw[1:]
    tbl = ezr.Tbl(ezr.csv(file))
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"

    diffs = []
    for c in tbl.cols.x:
        d = c.dist(ra[c.at], rb[c.at])
        if d > 0:
            diffs.append((d, c))
    diffs.sort(key=lambda p: -p[0])
    diffs = diffs[:top]

    print("Row %d (a) distance-to-heaven %.3f; row %d (b) %.3f (lower is better)"
          % (a, da, b, db))
    for y in tbl.cols.y:
        print("  goal %s: a=%s b=%s" % (y.name, raws[a][y.at], raws[b][y.at]))
    win = a if better == "a" else b
    print("Row %d is the smellier method (closer to the smell goals). "
          "Columns that differ most:" % win)
    reasons = []
    for d, c in diffs:
        va, vb = raws[a][c.at], raws[b][c.at]
        print("  %s: a=%s b=%s (normalized gap %.2f)" % (c.name, va, vb, d))
        reasons.append({"column": header[c.at], "a": va, "b": vb})
    return {"better": better, "reasons": reasons}


def main():
    file = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    res = explain(file, a, b)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
