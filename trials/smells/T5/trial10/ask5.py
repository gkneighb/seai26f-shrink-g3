import sys, json
from ezr import Tbl, csv, Tree, Num, Sym, some, the


def best_path(tree, tbl, vals):
    """Follow the lowest-loss child down the tree; collect constraints."""
    cons = {}
    order = []
    t = tree
    while t.at is not None:
        c = tbl.cols.all[t.at]
        yes_better = t.yes.mu <= t.no.mu
        nxt = t.yes if yes_better else t.no
        if isinstance(c, Sym):
            if yes_better:
                if c.name not in cons:
                    order.append(c.name)
                cons[c.name] = ("sym", t.v)
        else:
            if c.name not in cons:
                lo, hi = min(vals[c.name]), max(vals[c.name])
                cons[c.name] = ["num", lo, hi]
                order.append(c.name)
            e = cons[c.name]
            if e[0] == "num":
                if yes_better:
                    e[2] = min(e[2], t.v)
                else:
                    bigger = [x for x in vals[c.name] if x > t.v]
                    e[1] = max(e[1], min(bigger) if bigger else t.v)
        t = nxt
    return order, cons


def num(x):
    return int(x) if isinstance(x, bool) else x


def main(file):
    rows = list(csv(file))
    tbl = Tbl(rows)
    data = tbl.rows
    sample = some(data, 2000) if len(data) > 2000 else data
    tree = Tree(tbl, sample)
    print("Tree of rows ranked by distance to heaven (lower mu = smellier):")
    tree.show(tbl)

    vals = {}
    for c in tbl.cols.x:
        if isinstance(c, Num):
            vals[c.name] = [num(r[c.at]) for r in sample
                            if r[c.at] != "?"]
    order, cons = best_path(tree, tbl, vals)
    factors = []
    for name in order:
        e = cons[name]
        if e[0] == "sym":
            factors.append({"column": name, "value": e[1]})
        else:
            factors.append({"column": name, "lo": e[1], "hi": e[2]})
    factors = factors[:6]
    print("Smelly methods are characterised by:")
    for f in factors:
        print(" ", f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1])
