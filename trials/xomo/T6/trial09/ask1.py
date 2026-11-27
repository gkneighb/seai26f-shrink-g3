import sys
from ezr import Tbl, csv


def main(path, args):
    t = Tbl(csv(path))
    rows = t.rows
    f = t.wins()
    scored = sorted(range(len(rows)), key=lambda i: t.disty(rows[i]))
    best = scored[:5]
    print("Best plans by distance to heaven (lower is better):")
    for i in best:
        r = rows[i]
        print(i, round(t.disty(r), 4),
              [r[c.at] for c in t.cols.y], round(f(r), 1))
    import json
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
