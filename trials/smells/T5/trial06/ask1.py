import sys
from ezr import Tbl, csv


def score(tbl, rows):
    names = tbl.cols.names
    ys = [c.at for c in tbl.cols.y]
    idx = {n: i for i, n in enumerate(names)}
    tie = [idx[n] for n in ("LOC_method", "CYCLO_method", "ATFD_method",
                            "MAXNESTING_method", "CFNAMM_method", "FDP_method")
           if n in idx]
    mx = {}
    for a in tie:
        vals = [r[a] for r in rows if isinstance(r[a], (int, float))]
        mx[a] = max(vals) if vals and max(vals) > 0 else 1

    def key(i):
        r = rows[i]
        g = sum(r[a] for a in ys if isinstance(r[a], (int, float)))
        t = sum((r[a] / mx[a]) for a in tie if isinstance(r[a], (int, float)))
        return (-g, -t, i)
    return key


def main(argv):
    tbl = Tbl(csv(argv[1]))
    rows = tbl.rows
    key = score(tbl, rows)
    order = sorted(range(len(rows)), key=key)
    best = order[:5]
    names = tbl.cols.names
    print("Smelliest methods (rows numbered from 0), best first:")
    for i in best:
        r = rows[i]
        flags = {c.name: r[c.at] for c in tbl.cols.y}
        print(i, flags)
    print("RESULT " + __import__("json").dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv)
