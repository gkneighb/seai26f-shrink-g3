import sys, json
from ezr import Tbl, csv


def main(path, picks=None):
    t = Tbl(csv(path))
    rows = t.rows
    ycol = t.cols.y[0].at
    idx = [(r[ycol], i) for i, r in enumerate(rows) if r[ycol] != "?"]
    idx.sort()
    best = [i for _, i in idx[:5]]
    ys = sorted(v for v, _ in idx)
    med = ys[len(ys) // 2]
    print("Cheapest past training configs (lowest bill); median bill = %s" % med)
    names = t.cols.names
    for i in best:
        print("row", i, "bill", rows[i][ycol])
        print("   ", {n: rows[i][k] for k, n in enumerate(names) if k != ycol})
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
