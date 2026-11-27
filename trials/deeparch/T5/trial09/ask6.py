import sys
from ezr import Tbl, csv, Num


def raw_rows(file):
    out = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def main(file, ia, ib):
    raw = raw_rows(file)
    names, rawrows = raw[0], raw[1:]
    tbl = Tbl(csv(file))
    ra, rb = tbl.rows[ia], tbl.rows[ib]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    goal = tbl.cols.y[0]
    print("Row a (%d): %s = %s, distance to heaven %.3f" %
          (ia, goal.name, rawrows[ia][goal.at], da))
    print("Row b (%d): %s = %s, distance to heaven %.3f" %
          (ib, goal.name, rawrows[ib][goal.at], db))
    win = ia if better == "a" else ib
    print("Launch row %s (row %d): lower bill (%s vs %s)." %
          (better, win, rawrows[ia][goal.at] if better == "a" else rawrows[ib][goal.at],
           rawrows[ib][goal.at] if better == "a" else rawrows[ia][goal.at]))
    diffs = []
    for c in tbl.cols.x:
        va, vb = ra[c.at], rb[c.at]
        if rawrows[ia][c.at] == rawrows[ib][c.at]:
            continue
        diffs.append((c.dist(va, vb), c))
    diffs.sort(key=lambda p: -p[0])
    reasons = []
    for d, c in diffs[:3]:
        print("  %s: a=%s b=%s (normalized gap %.2f)" %
              (c.name, rawrows[ia][c.at], rawrows[ib][c.at], d))
        reasons.append({"column": c.name,
                        "a": rawrows[ia][c.at],
                        "b": rawrows[ib][c.at]})
    import json
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
