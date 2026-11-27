import sys
from ezr import Tbl, csv


def main(path):
    t = Tbl(csv(path))
    rows = t.rows
    # rank every row by distance to heaven over all four goals
    ranked = sorted(range(len(rows)), key=lambda i: t.disty(rows[i]))
    best = ranked[:5]
    names = [c.name for c in t.cols.y]
    print("Goals:", names)
    print("Best 5 plans (row number, d2h, goals):")
    for i in best:
        r = rows[i]
        print(i, round(t.disty(r), 4), [r[c.at] for c in t.cols.y])
    return best


if __name__ == "__main__":
    best = main(sys.argv[1])
    import json
    print("RESULT " + json.dumps({"best": best}))
