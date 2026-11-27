import sys, json
from ezr import Tbl, csv


def main(path, extra):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    gi = tbl.cols.y[0].at
    idx = [i for i, r in enumerate(rows) if r[gi] != "?"]
    idx.sort(key=lambda i: rows[i][gi])
    best = idx[:5]
    names = tbl.cols.names
    print("Cheapest past training configs (lowest %s):" % names[gi])
    for i in best:
        print(i, dict(zip(names, rows[i])))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
