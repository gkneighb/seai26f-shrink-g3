import sys
from ezr import Tbl, csv


def main(path, picks=None):
    tbl = Tbl(csv(path))
    d = tbl.Y()
    # Goals are all in the csv rows already (not "?"), so disty works directly.
    scored = sorted(range(len(tbl.rows)), key=lambda i: d(tbl.rows[i]))
    best = scored[:5]
    names = [c.name for c in tbl.cols.y]
    print("Top plans by distance to heaven over", names)
    for i in best:
        r = tbl.rows[i]
        print(i, round(d(r), 4), [r[c.at] for c in tbl.cols.y])
    import json
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
