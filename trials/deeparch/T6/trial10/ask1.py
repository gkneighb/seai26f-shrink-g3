import sys, json
from ezr import Tbl, csv


def main(path, picks=None):
    t = Tbl(csv(path))
    gi = t.cols.y[0].at
    rows = t.rows
    idx = [i for i, r in enumerate(rows) if r[gi] != "?"]
    idx.sort(key=lambda i: rows[i][gi])
    best = idx[:5]
    print("Cheapest training configs (lowest Aws-theano- bill):")
    names = t.cols.names
    for i in best:
        r = rows[i]
        print("row", i, "bill", r[gi], {n: r[k] for k, n in enumerate(names) if k != gi})
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
