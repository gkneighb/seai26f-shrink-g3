import sys, json
from ezr import Tbl, csv


def main(path, extra):
    t = Tbl(csv(path))
    ycol = t.cols.y[0]
    rows = t.rows
    idx = {id(r): i for i, r in enumerate(rows)}
    ranked = sorted(rows, key=lambda r: (r[ycol.at], idx[id(r)]))
    top = ranked[:5]
    print("Cheapest past training configs (lowest %s):" % ycol.name)
    print("row, bill, config")
    for r in top:
        print(idx[id(r)], r[ycol.at], [r[c.at] for c in t.cols.x])
    print("RESULT " + json.dumps({"best": [idx[id(r)] for r in top]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
