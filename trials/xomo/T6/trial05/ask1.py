import sys
from ezr import Tbl, csv


def main(path, extra):
    t = Tbl(csv(path))
    rows = t.rows
    scored = sorted(range(len(rows)), key=lambda i: t.disty(rows[i]))
    best = scored[:5]
    print("Header goals:", [c.name for c in t.cols.y])
    print("Best 5 plans by distance to heaven (all four goals together):")
    for i in best:
        r = rows[i]
        print(i, round(t.disty(r), 4), [r[c.at] for c in t.cols.y])
    print("RESULT " + __import__("json").dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
