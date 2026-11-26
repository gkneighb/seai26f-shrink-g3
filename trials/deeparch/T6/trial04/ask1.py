import sys, json
from ezr import csv, Tbl


def load(path):
    return Tbl(csv(path))


def cheapest(tbl, only=None, k=5):
    y = tbl.cols.y[0]
    idx = range(len(tbl.rows)) if only is None else only
    cand = [(tbl.rows[i][y.at], i) for i in idx
            if 0 <= i < len(tbl.rows) and tbl.rows[i][y.at] != "?"]
    cand.sort(key=lambda p: (p[0], p[1]))
    return y, cand[:k], cand


def main(argv):
    tbl = load(argv[1])
    only = [int(a) for a in argv[2:]] if len(argv) > 2 else None
    y, top, cand = cheapest(tbl, only)
    print("Cheapest past training configs (lowest %s); overall mean %.4g, sd %.4g"
          % (y.name, y.mid(), y.div()))
    names = tbl.cols.names
    for v, i in top:
        r = tbl.rows[i]
        cfg = ", ".join("%s=%s" % (c.name, r[c.at]) for c in tbl.cols.x)
        print("row %d: bill=%s  (%.2f sd below mean)  %s"
              % (i, v, (y.mid() - v) / (y.div() + 1e-32), cfg))
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv)
