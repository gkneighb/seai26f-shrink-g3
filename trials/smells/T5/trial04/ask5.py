import sys, json
from ezr import Tbl, Tree, Num, Sym, csv, show


def smelly(tbl, r):
    return 1 if any(r[y.at] == 1 for y in tbl.cols.y) else 0


def best_path(t, path=None):
    path = path or []
    if t.at is None:
        return t.mu, path, len(t.here.rows)
    a = best_path(t.yes, path + [(t.at, t.v, True)])
    b = best_path(t.no, path + [(t.at, t.v, False)])
    return a if a[0] <= b[0] else b


def main(file):
    tbl = Tbl(csv(file))
    rows = tbl.rows
    n = len(rows)
    sm = [smelly(tbl, r) for r in rows]
    print("rows:", n, "smelly:", sum(sm), "rate: %.3f" % (sum(sm) / max(1, n)))
    ymap = {id(r): 1 - s for r, s in zip(rows, sm)}
    t = Tree(tbl, rows, Y=lambda r: ymap[id(r)])
    t.show(tbl)
    mu, path, size = best_path(t)
    print("best leaf: smelly rate %.3f over %d rows" % (1 - mu, size))
    cons = {}
    order = []
    for at, v, yes in path:
        c = tbl.cols.all[at]
        vals = [r[at] for r in rows if r[at] != "?"]
        if isinstance(c, Sym):
            if yes:
                cons[at] = ("v", v)
                if at not in order: order.append(at)
            continue
        lo, hi = cons.get(at, ("r", min(vals), max(vals)))[1:]
        if yes:
            hi = min(hi, v)
        else:
            above = [x for x in vals if x > v]
            lo = max(lo, min(above)) if above else lo
        cons[at] = ("r", lo, hi)
        if at not in order: order.append(at)
    factors = []
    for at in order[:6]:
        c = tbl.cols.all[at]
        k = cons[at]
        if k[0] == "v":
            factors.append({"column": c.name, "value": k[1]})
        else:
            factors.append({"column": c.name, "lo": k[1], "hi": k[2]})
    print("Smelly methods are characterised by:")
    for f in factors:
        print(" ", f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1])
