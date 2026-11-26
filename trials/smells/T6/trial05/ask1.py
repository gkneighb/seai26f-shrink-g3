import sys
from ezr import Tbl, csv


def score(t, row):
    # Distance to heaven over the goal columns; unknown goals count as worst.
    d = 0
    for y in t.cols.y:
        v = row[y.at]
        g = 0 if v == "?" else y.norm(v)
        d += (y.heaven - g) ** 2
    return d


def main(path, only=None):
    t = Tbl(csv(path))
    names = t.cols.names
    idx = [names.index(n) for n in ("ATFD_method", "LOC_method", "CYCLO_method") if n in names]

    def tie(r):
        return -sum(r[i] if isinstance(r[i], (int, float)) else 0 for i in idx)

    ids = list(range(len(t.rows)))
    if only:
        ids = [i for i in only if 0 <= i < len(t.rows)]
    ids.sort(key=lambda i: (score(t, t.rows[i]), tie(t.rows[i]), i))
    best = ids[:5]
    print("Smelliest methods (row numbers, best first):")
    for i in best:
        r = t.rows[i]
        print(i, {y.name: r[y.at] for y in t.cols.y})
    print("RESULT " + __import__("json").dumps({"best": best}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], [int(a) for a in args[1:]] or None)
