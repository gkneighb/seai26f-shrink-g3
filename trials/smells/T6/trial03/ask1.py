import sys
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def rank_rows(tbl, idxs):
    names = tbl.cols.names
    def col(n):
        return names.index(n) if n in names else None
    loc, cyc = col("LOC_method"), col("CYCLO_method")

    def key(i):
        r = tbl.rows[i]
        tie = 0
        for c in (loc, cyc):
            if c is not None and isinstance(r[c], (int, float)):
                tie -= r[c]
        return (tbl.disty(r), tie, i)

    return sorted(idxs, key=key)


def main(argv):
    tbl = load(argv[1])
    n = len(tbl.rows)
    if len(argv) > 2:
        idxs = [int(a) for a in argv[2:] if a.strip().lstrip("-").isdigit()]
        idxs = [i for i in idxs if 0 <= i < n]
    else:
        idxs = list(range(n))
    best = rank_rows(tbl, idxs)[:5]
    names = tbl.cols.names
    gi = [c.at for c in tbl.cols.y]
    print("Smelliest methods (both Is_LM+ and Is_FE+ preferred):")
    for i in best:
        r = tbl.rows[i]
        goals = ", ".join("%s=%s" % (names[g], r[g]) for g in gi)
        print("row %d: %s" % (i, goals))
    import json
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv)
