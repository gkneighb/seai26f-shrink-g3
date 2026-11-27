import sys
from ezr import Tbl, csv


def rank(path, k=5):
    tbl = Tbl(csv(path))
    names = tbl.cols.names
    ys = tbl.cols.y
    xs = [c for c in tbl.cols.all if c.name in
          ("ATFD_method", "LOC_method", "CYCLO_method", "FDP_method")]

    def tie(r):
        vals = [c.norm(r[c.at]) for c in xs if r[c.at] != "?"]
        return sum(vals) / len(vals) if vals else 0

    idx = list(range(len(tbl.rows)))
    idx.sort(key=lambda j: (tbl.disty(tbl.rows[j]), -tie(tbl.rows[j])))
    return tbl, ys, idx[:k]


def main():
    path = sys.argv[1]
    tbl, ys, best = rank(path)
    print("Smelliest methods (row numbers from 0), best first:")
    for j in best:
        r = tbl.rows[j]
        print("row %d: %s" % (j, ", ".join("%s=%s" % (y.name, r[y.at]) for y in ys)))
    import json
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
