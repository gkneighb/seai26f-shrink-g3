import sys, json
from ezr import csv, Tbl


def main(path, extra):
    src = list(csv(path))
    t = Tbl(src)
    yi = t.cols.y[0].at
    rows = t.rows
    scored = []
    for n, r in enumerate(rows):
        v = r[yi]
        if v == "?":
            continue
        scored.append((v, n))
    scored.sort()
    top = scored[:5]
    print("Cheapest past training configs (lowest bill, Aws-theano-):")
    names = t.cols.names
    for v, n in top:
        print("row", n, "bill", v, dict(zip(names[:-1], rows[n][:-1])))
    print("RESULT " + json.dumps({"best": [n for _, n in top]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
