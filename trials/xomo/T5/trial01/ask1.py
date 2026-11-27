import sys
from ezr import Tbl, csv


def main(path, extra=None):
    t = Tbl(csv(path))
    ys = [(i, t.disty(r)) for i, r in enumerate(t.rows)]
    ys.sort(key=lambda p: p[1])
    best = [i for i, _ in ys[:5]]
    print("Top 5 rows by distance to heaven over all goals (lower is better):")
    for i, d in ys[:5]:
        r = t.rows[i]
        print(i, round(d, 4), [r[c.at] for c in t.cols.y])
    import json
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
