import sys
from ezr import Tbl, csv


def main(path, picks=None):
    t = Tbl(csv(path))
    rows = t.rows
    scored = sorted(range(len(rows)), key=lambda i: t.disty(rows[i]))
    best = scored[:5]
    print("Top 5 plans by distance to heaven over effort, months, defects, risks:")
    names = [c.name for c in t.cols.y]
    print("row d2h " + " ".join(names))
    for i in best:
        r = rows[i]
        print(i, round(t.disty(r), 4), [r[c.at] for c in t.cols.y])
    print("RESULT " + __import__("json").dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
