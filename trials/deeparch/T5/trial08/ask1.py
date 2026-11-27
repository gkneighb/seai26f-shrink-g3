import sys
from ezr import Tbl, csv


def main(path, picks=None):
    t = Tbl(csv(path))
    # Aws-theano- is the only goal; lower is better
    y = t.cols.y[0].at
    scored = [(r[y], i) for i, r in enumerate(t.rows) if r[y] != "?"]
    scored.sort()
    best = [i for _, i in scored[:5]]
    print("Cheapest past training configs (lowest bill):")
    names = t.cols.names
    for v, i in scored[:5]:
        print("row", i, "bill", v, dict(zip(names, t.rows[i])))
    print("RESULT " + __import__("json").dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
