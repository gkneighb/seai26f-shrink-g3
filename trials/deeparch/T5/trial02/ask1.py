import sys, json
from ezr import csv, Tbl


def load(path):
    return Tbl(csv(path))


def cheapest(tbl, subset=None, k=5):
    y = tbl.cols.y[0]
    cand = range(len(tbl.rows)) if subset is None else subset
    ok = [i for i in cand
          if 0 <= i < len(tbl.rows) and tbl.rows[i][y.at] != "?"]
    ok.sort(key=lambda i: (tbl.rows[i][y.at], i))
    return ok[:k], y


def main(argv):
    tbl = load(argv[0])
    subset = [int(a) for a in argv[1:]] if len(argv) > 1 else None
    best, y = cheapest(tbl, subset)
    vals = [r[y.at] for r in tbl.rows if r[y.at] != "?"]
    print("Cheapest past training configs (lowest %s):" % y.name)
    if vals:
        sv = sorted(vals)
        print("median bill: %s, min: %s, max: %s" % (sv[len(sv)//2], sv[0], sv[-1]))
    names = tbl.cols.names
    for i in best:
        r = tbl.rows[i]
        cfg = ", ".join("%s=%s" % (names[c.at], r[c.at]) for c in tbl.cols.x)
        print("row %d: bill=%s | %s" % (i, r[y.at], cfg))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1:])
