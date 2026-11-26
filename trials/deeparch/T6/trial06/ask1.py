import sys, json
from ezr import Tbl, csv


def main(path, picks=None):
    t = Tbl(csv(path))
    ycol = t.cols.y[0]
    rows = t.rows
    idx = list(range(len(rows)))
    # lower bill is better; sort by raw goal value ascending
    idx.sort(key=lambda k: rows[k][ycol.at])
    top = idx[:5]
    print("Cheapest training configs (lowest %s):" % ycol.name)
    print("mean bill: %.4g" % ycol.mid())
    names = t.cols.names
    for k in top:
        print("row", k, "bill", rows[k][ycol.at])
        print("   ", dict(zip(names[:-1], rows[k][:-1])))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
