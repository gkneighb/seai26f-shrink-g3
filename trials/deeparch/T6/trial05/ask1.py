import sys
from ezr import csv, Tbl, adds, Num


def load(path):
    return Tbl(csv(path))


def cheapest(tbl, subset=None, k=5):
    y = tbl.cols.y[0]
    idx = range(len(tbl.rows)) if not subset else subset
    cand = [i for i in idx
            if 0 <= i < len(tbl.rows) and tbl.rows[i][y.at] != "?"]
    cand.sort(key=lambda i: (tbl.rows[i][y.at], i))
    return y, cand[:k]


def main(argv):
    tbl = load(argv[0])
    subset = [int(a) for a in argv[1:]] if len(argv) > 1 else None
    y, top = cheapest(tbl, subset)
    vals = sorted(r[y.at] for r in tbl.rows if r[y.at] != "?")
    med = vals[len(vals) // 2]
    sd = y.div()
    print("Cheapest past training configs (%s): overall median %.4g, mean %.4g, sd %.4g"
          % (y.name, med, y.mu, sd))
    names = tbl.cols.names
    for i in top:
        r = tbl.rows[i]
        z = (r[y.at] - y.mu) / (sd + 1e-32)
        print("row %d: bill=%.4g (z=%.2f)" % (i, r[y.at], z))
        print("   " + ", ".join("%s=%s" % (names[c.at], r[c.at]) for c in tbl.cols.x))
    print("RESULT " + __import__("json").dumps({"best": top}))


if __name__ == "__main__":
    main(sys.argv[1:])
