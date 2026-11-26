import sys, json
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def cheapest(tbl, subset=None, k=5):
    y = tbl.cols.y[0]
    idx = range(len(tbl.rows)) if subset is None else subset
    cand = [(tbl.rows[i][y.at], i) for i in idx
            if 0 <= i < len(tbl.rows) and tbl.rows[i][y.at] != "?"]
    cand.sort(key=lambda p: (p[0], p[1]))
    return cand[:k], cand


def main():
    tbl = load(sys.argv[1])
    subset = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    top, cand = cheapest(tbl, subset)
    y = tbl.cols.y[0]
    vals = sorted(v for v, _ in cand)
    med = vals[len(vals) // 2] if vals else float("nan")
    print("Cheapest past training configs (goal %s, lower is better)" % y.name)
    print("median bill: %s, mean: %.4g, sd: %.4g" % (med, y.mid(), y.div()))
    names = tbl.cols.names
    for v, i in top:
        row = tbl.rows[i]
        desc = ", ".join("%s=%s" % (c.name, row[c.at]) for c in tbl.cols.x)
        print("row %d: bill=%s  (%s)" % (i, v, desc))
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main()
