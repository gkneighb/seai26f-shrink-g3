import sys, json
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def cheapest(tbl, only=None, k=5):
    y = tbl.cols.y[0]
    idx = range(len(tbl.rows)) if only is None else [i for i in only if 0 <= i < len(tbl.rows)]
    cand = [(tbl.disty(tbl.rows[i]), i) for i in idx if tbl.rows[i][y.at] != "?"]
    cand.sort(key=lambda p: (p[0], p[1]))
    return cand[:k]


def main(argv):
    tbl = load(argv[1])
    only = [int(a) for a in argv[2:]] if len(argv) > 2 else None
    y = tbl.cols.y[0]
    vals = sorted(r[y.at] for r in tbl.rows if r[y.at] != "?")
    med = vals[len(vals) // 2] if vals else None
    print("Cheapest past training configs (%s; median %s, min %s):" % (y.name, med, vals[0] if vals else None))
    top = cheapest(tbl, only)
    names = tbl.cols.names
    for d, i in top:
        r = tbl.rows[i]
        print("row %d: bill=%s  " % (i, r[y.at]) +
              " ".join("%s=%s" % (n, r[j]) for j, n in enumerate(names) if j != y.at))
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv)
