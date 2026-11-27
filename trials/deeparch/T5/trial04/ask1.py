import sys, json
from ezr import Tbl, csv


def load(file):
    return Tbl(csv(file))


def cheapest(tbl, ids=None, k=5):
    y = tbl.cols.y[0]
    ids = range(len(tbl.rows)) if not ids else ids
    cand = [(tbl.rows[i][y.at], i) for i in ids
            if 0 <= i < len(tbl.rows)
            and tbl.rows[i][y.at] != "?"
            and isinstance(tbl.rows[i][y.at], (int, float))]
    cand.sort()
    return y, cand[:k], cand


def main(argv):
    tbl = load(argv[1])
    ids = [int(a) for a in argv[2:]]
    y, top, cand = cheapest(tbl, ids)
    vals = [v for v, _ in cand]
    print("Cheapest past training configs (lowest %s):" % y.name)
    if vals:
        print("median bill: %.4g, mean: %.4g, sd: %.4g"
              % (vals[len(vals) // 2], y.mid(), y.div()))
    names = tbl.cols.names
    for v, i in top:
        r = tbl.rows[i]
        cfg = ", ".join("%s=%s" % (c.name, r[c.at]) for c in tbl.cols.x)
        print("row %d: bill=%s | %s" % (i, v, cfg))
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv)
