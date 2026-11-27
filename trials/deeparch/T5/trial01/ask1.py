import sys, json
from ezr import Tbl, csv


def main(path, picks=None):
    t = Tbl(csv(path))
    ycol = t.cols.y[0]
    rows = t.rows
    idx = list(range(len(rows)))
    # lower bill is better; "unusually cheap" = lowest values
    valid = [i for i in idx if rows[i][ycol.at] != "?"]
    order = sorted(valid, key=lambda i: rows[i][ycol.at])
    best = order[:5]
    print("Rows (0-based) with unusually cheap training bills (%s):" % ycol.name)
    print("mean=%.4g sd=%.4g" % (ycol.mid(), ycol.div()))
    for i in best:
        print(i, rows[i][ycol.at], rows[i])
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
