import sys, json
from ezr import Tbl, csv


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def main(path, ia, ib):
    tbl = Tbl(csv(path))
    raw = raw_rows(path)[1:]
    ra, rb = tbl.rows[ia], tbl.rows[ib]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    y = tbl.cols.y[0]
    print("Row a (%d): %s = %s, distance to heaven %.3f" % (ia, y.name, raw[ia][y.at], da))
    print("Row b (%d): %s = %s, distance to heaven %.3f" % (ib, y.name, raw[ib][y.at], db))
    win, lose = (ia, ib) if better == "a" else (ib, ia)
    print("Launch row %s: it has the lower training bill (%s vs %s)." %
          (better, raw[win][y.at], raw[lose][y.at]))
    diffs = []
    for c in tbl.cols.x:
        d = c.dist(ra[c.at], rb[c.at])
        if raw[ia][c.at] != raw[ib][c.at]:
            diffs.append((d, c))
    diffs.sort(key=lambda t: -t[0])
    reasons = []
    for d, c in diffs[:3]:
        print("  %s: a=%s b=%s (normalised gap %.2f)" %
              (c.name, raw[ia][c.at], raw[ib][c.at], d))
        reasons.append({"column": c.name, "a": raw[ia][c.at], "b": raw[ib][c.at]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
