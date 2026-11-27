import sys
from ezr import Tbl, csv


def main(path, picks=None):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    scored = sorted(range(len(rows)), key=lambda i: tbl.disty(rows[i]))
    best = scored[:5]
    print("Top 5 plans by distance to heaven over effort, months, defects, risks (lower is better):")
    names = [c.name for c in tbl.cols.y]
    print("row", *names)
    for i in best:
        print(i, *[rows[i][c.at] for c in tbl.cols.y], round(tbl.disty(rows[i]), 4))
    import json
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
