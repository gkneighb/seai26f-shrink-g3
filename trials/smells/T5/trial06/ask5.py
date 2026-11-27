import sys, json
from ezr import csv, Tbl, Tree, some, the, Num


def load(path):
    return Tbl(csv(path))


def best_leaf(t, conds, out):
    if t.at is None:
        out.append((t.mu, len(t.here.rows), conds))
        return
    best_leaf(t.yes, conds + [(t.at, "yes", t.v)], out)
    best_leaf(t.no, conds + [(t.at, "no", t.v)], out)


def main(path):
    tbl = load(path)
    rows = tbl.rows
    if len(rows) > 3000:
        rows = some(rows, 3000)
    tree = Tree(tbl, rows)
    tree.show(tbl)
    leaves = []
    best_leaf(tree, [], leaves)
    leaves = [l for l in leaves if l[1] >= the.leaf] or leaves
    mu, n, conds = min(leaves, key=lambda l: l[0])
    print("best leaf: d2h=%.3f rows=%d" % (mu, n))
    names = tbl.cols.names
    bounds = {}
    order = []
    for at, side, v in conds:
        if at not in bounds:
            bounds[at] = [-float("inf"), float("inf")]
            order.append(at)
        b = bounds[at]
        if side == "yes":
            b[1] = min(b[1], v)
        else:
            b[0] = max(b[0], v)
    factors = []
    for at in order:
        lo, hi = bounds[at]
        vals = [r[at] for r in tbl.rows
                if isinstance(r[at], (int, float)) and not isinstance(r[at], bool)]
        isbool = any(isinstance(r[at], bool) for r in tbl.rows[:50])
        if isbool:
            factors.append({"column": names[at], "value": bool(hi >= 1 if hi != float("inf") else True) if lo == -float("inf") else bool(lo < 1)})
            continue
        if not vals:
            continue
        allint = all(float(x).is_integer() for x in vals)
        if lo != -float("inf") and allint and float(lo).is_integer():
            lo = lo + 1
        if lo == -float("inf"):
            lo = min(vals)
        if hi == float("inf"):
            hi = max(vals)
        if lo == hi:
            factors.append({"column": names[at], "value": lo})
        else:
            factors.append({"column": names[at], "lo": lo, "hi": hi})
    factors = factors[:6]
    for f in factors:
        print(f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1])
