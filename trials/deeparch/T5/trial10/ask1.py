import sys, json
from ezr import csv, Tbl


def main(path, picks=None):
    rows = list(csv(path))
    t = Tbl(rows)
    # Aws-theano- is the only goal; lower is better.
    gi = t.cols.y[0].at
    idx = [(r[gi], n) for n, r in enumerate(t.rows) if r[gi] != "?"]
    idx.sort(key=lambda p: (p[0], p[1]))
    best = [n for _, n in idx[:5]]
    print("Cheapest past training configs (lowest %s):" % t.cols.names[gi])
    names = t.cols.names
    for n in best:
        r = t.rows[n]
        print("row", n, "bill", r[gi], " ".join("%s=%s" % (names[c.at], r[c.at]) for c in t.cols.x))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
