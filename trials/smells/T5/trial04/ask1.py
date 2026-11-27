import sys, json
from ezr import Tbl, csv


def load(file):
    return Tbl(csv(file))


def rank(tbl, subset=None):
    idx = list(range(len(tbl.rows))) if not subset else \
        [i for i in subset if 0 <= i < len(tbl.rows)]
    ys = tbl.cols.y
    def key(i):
        r = tbl.rows[i]
        tot = sum(float(r[y.at]) for y in ys)
        return (-tot, tbl.disty(r), i)
    return sorted(idx, key=key)


def main(argv):
    tbl = load(argv[0])
    subset = [int(a) for a in argv[1:]] if len(argv) > 1 else None
    order = rank(tbl, subset)
    top = order[:5]
    names = [y.name for y in tbl.cols.y]
    print("Smelliest methods (rows numbered from 0), best first:")
    for i in top:
        r = tbl.rows[i]
        print("row %d: %s" % (i, ", ".join(
            "%s=%s" % (y.name, r[y.at]) for y in tbl.cols.y)))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main(sys.argv[1:])
