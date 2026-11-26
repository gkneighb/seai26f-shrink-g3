import sys
from ezr import csv, Tbl


def load(path):
    return Tbl(csv(path))


def rank(tbl, subset=None):
    names = tbl.cols.names
    loc = names.index("LOC_method") if "LOC_method" in names else None
    cyc = names.index("CYCLO_method") if "CYCLO_method" in names else None
    idx = subset if subset else range(len(tbl.rows))

    def key(i):
        r = tbl.rows[i]
        size = r[loc] if loc is not None and r[loc] != "?" else 0
        cx = r[cyc] if cyc is not None and r[cyc] != "?" else 0
        return (tbl.disty(r), -size, -cx, i)

    return sorted(idx, key=key)


def main(argv):
    tbl = load(argv[0])
    subset = None
    if len(argv) > 1:
        subset = [int(a) for a in argv[1:] if a.isdigit() and int(a) < len(tbl.rows)]
    order = rank(tbl, subset)
    best = order[:5]
    names = tbl.cols.names
    ys = [c.at for c in tbl.cols.y]
    print("Smelliest methods (row numbers from 0), best first:")
    for i in best:
        r = tbl.rows[i]
        print("row", i, {names[a]: r[a] for a in ys})
    import json
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1:])
