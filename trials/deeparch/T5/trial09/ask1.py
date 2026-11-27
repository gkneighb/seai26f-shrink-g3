import sys, json
from ezr import Tbl, csv


def main(path, picks=None):
    tbl = Tbl(csv(path))
    names = tbl.cols.names
    ycol = tbl.cols.y[0].at
    rows = tbl.rows
    idx = [(r[ycol], i) for i, r in enumerate(rows) if r[ycol] != "?"]
    idx.sort(key=lambda t: (t[0], t[1]))
    best = [i for _, i in idx[:5]]
    print("Cheapest past training configs (lowest %s):" % names[ycol])
    for i in best:
        r = rows[i]
        print("row %d: bill=%s  config=%s" % (
            i, r[ycol], [r[c.at] for c in tbl.cols.x]))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: script.py <csv> [row numbers]")
    main(sys.argv[1], sys.argv[2:])
