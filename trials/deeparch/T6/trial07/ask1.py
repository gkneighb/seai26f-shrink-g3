import sys, json
from ezr import Tbl, csv


def main(path, picks):
    tbl = Tbl(csv(path))
    ycol = tbl.cols.y[0]
    vals = []
    for i, r in enumerate(tbl.rows):
        v = r[ycol.at]
        if v == "?" or not isinstance(v, (int, float)):
            continue
        vals.append((v, i))
    vals.sort()
    best = [i for _, i in vals[:5]]
    print("Cheapest past training configs (lowest %s):" % ycol.name)
    names = tbl.cols.names
    for v, i in vals[:5]:
        row = tbl.rows[i]
        cfg = ", ".join("%s=%s" % (names[c.at], row[c.at]) for c in tbl.cols.x)
        print("row %d: bill=%s | %s" % (i, v, cfg))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
