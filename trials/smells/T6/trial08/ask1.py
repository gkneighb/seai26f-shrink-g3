import sys, json
from ezr import Tbl, csv


def score(t, row):
    # Gap to heaven over both goals; unknown goal cells count as the worst case.
    ys = t.cols.y
    if any(row[y.at] == "?" for y in ys):
        return 1.0
    return t.disty(row)


def main(path, picks=None):
    t = Tbl(csv(path))
    names = t.cols.names
    loc = names.index("LOC_method") if "LOC_method" in names else None
    cyc = names.index("CYCLO_method") if "CYCLO_method" in names else None

    def tie(r):
        a = r[loc] if loc is not None and r[loc] != "?" else 0
        b = r[cyc] if cyc is not None and r[cyc] != "?" else 0
        return -(a + b)

    idx = sorted(range(len(t.rows)),
                 key=lambda i: (score(t, t.rows[i]), tie(t.rows[i]), i))
    best = idx[:5]
    print("Smelliest methods (both Is_LM+ and Is_FE+ preferred), best first:")
    for i in best:
        r = t.rows[i]
        print("row %d: d2h=%.3f LM=%s FE=%s" % (
            i, score(t, r), r[names.index("Is_LM+")], r[names.index("Is_FE+")]))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
