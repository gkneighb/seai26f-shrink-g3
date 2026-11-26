import sys
from ezr import Tbl, csv


def main(path, picks=None):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    # rank every row by distance to heaven over all four goals (lower is better)
    scored = sorted(range(len(rows)), key=lambda i: (tbl.disty(rows[i]), i))
    best = scored[:5]
    print("Goals:", [c.name for c in tbl.cols.y])
    print("Rows examined:", len(rows))
    print("Top 5 plans by combined distance to heaven (0 = ideal):")
    for i in best:
        r = rows[i]
        print("row %d  d2h=%.3f  %s" % (
            i, tbl.disty(r), [r[c.at] for c in tbl.cols.y]))
    import json
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
