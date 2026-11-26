import sys
from ezr import Tbl, csv


def main(path, picks=None):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    # Rank every row by distance to heaven over all four goals (lower is better).
    idx = sorted(range(len(rows)), key=lambda k: (tbl.disty(rows[k]), k))
    best = idx[:5]
    names = [c.name for c in tbl.cols.y]
    print("Top 5 plans by combined distance to heaven (goals: %s)" % ", ".join(names))
    for k in best:
        r = rows[k]
        vals = ", ".join("%s=%s" % (c.name, r[c.at]) for c in tbl.cols.y)
        print("row %d: d2h=%.3f  %s" % (k, tbl.disty(r), vals))
    print("RESULT " + __import__("json").dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
