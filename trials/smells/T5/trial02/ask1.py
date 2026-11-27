import sys, json
from ezr import Tbl, csv


def load(file):
    return Tbl(csv(file))


def smelliest(tbl, subset=None, k=5):
    names = tbl.cols.names
    loc_at = names.index("LOC_method") if "LOC_method" in names else None
    idx = list(range(len(tbl.rows))) if subset is None else subset

    def key(i):
        r = tbl.rows[i]
        try:
            d = tbl.disty(r)
        except Exception:
            d = 1.0
        loc = r[loc_at] if loc_at is not None and isinstance(r[loc_at], (int, float)) else 0
        return (d, -loc)

    return sorted(idx, key=key)[:k]


def main(argv):
    tbl = load(argv[0])
    subset = None
    if len(argv) > 1:
        subset = [int(a) for a in argv[1:] if a.strip().lstrip("-").isdigit()]
        subset = [i for i in subset if 0 <= i < len(tbl.rows)]
    best = smelliest(tbl, subset)
    names = tbl.cols.names
    print("Smelliest methods (Is_LM+ and Is_FE+ both high), review these first:")
    for i in best:
        r = tbl.rows[i]
        print("row %d: Is_LM+=%s Is_FE+=%s LOC=%s CYCLO=%s" % (
            i, r[names.index("Is_LM+")], r[names.index("Is_FE+")],
            r[names.index("LOC_method")], r[names.index("CYCLO_method")]))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1:])
