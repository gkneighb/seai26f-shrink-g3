import sys, json
from ezr import Tbl, Tree, csv, Num, the


def best_path(t, path=()):
    if t.at is None:
        return t.mu, list(path)
    a = best_path(t.yes, path + ((t.at, "<=", t.v),))
    b = best_path(t.no, path + ((t.at, ">", t.v),))
    return a if a[0] <= b[0] else b


def main(argv):
    tbl = Tbl(csv(argv[1]))
    rows = tbl.rows
    names = tbl.cols.names
    tree = Tree(tbl, rows)
    tree.show(tbl)
    mu, path = best_path(tree)
    print("best leaf distance-to-heaven: %.3f" % mu)
    bounds, order = {}, []
    for at, op, v in path:
        vals = sorted({r[at] for r in rows if r[at] != "?"})
        if at not in bounds:
            bounds[at] = [vals[0], vals[-1], vals]
            order.append(at)
        b = bounds[at]
        if op == "<=":
            b[1] = min(b[1], v)
        else:
            higher = [x for x in b[2] if x > v]
            if higher:
                b[0] = max(b[0], min(higher))
    factors = []
    for at in order[:6]:
        lo, hi, _ = bounds[at]
        if lo == hi:
            factors.append({"column": names[at], "value": lo})
        else:
            factors.append({"column": names[at], "lo": lo, "hi": hi})
    for f in factors:
        print("smelly methods tend to have:", f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv)
