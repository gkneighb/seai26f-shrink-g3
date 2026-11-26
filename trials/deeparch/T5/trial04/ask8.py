import sys, json, itertools
from ezr import Tbl, Tree, csv, the, Num


def load(path):
    return Tbl(csv(path))


def search(tbl, tree, row, med, maxk=3):
    xs = [c for c in tbl.cols.x if isinstance(c, Num)]
    vals, span = {}, {}
    for c in xs:
        v = sorted({r[c.at] for r in tbl.rows if r[c.at] != "?"})
        if len(v) > 12:
            v = [v[int(i * (len(v) - 1) / 11)] for i in range(12)]
        vals[c.at] = v
        allv = [r[c.at] for r in tbl.rows if r[c.at] != "?"]
        span[c.at] = (max(allv) - min(allv)) or 1
    for k in range(1, maxk + 1):
        best = None
        for cols in itertools.combinations(xs, k):
            opts = [[v for v in vals[c.at] if v != row[c.at]] for c in cols]
            for combo in itertools.product(*opts):
                r2 = list(row)
                cost = 0
                for c, v in zip(cols, combo):
                    r2[c.at] = v
                    cost += abs(v - row[c.at]) / span[c.at]
                p = tree.leaf(tbl, r2)
                if p < med and (best is None or cost < best[0]):
                    best = (cost, {c.name: v for c, v in zip(cols, combo)}, p)
        if best:
            return best
    return None


def main(path, idx):
    the.maxd = 6
    tbl = load(path)
    y = tbl.cols.y[0]
    ys = sorted(r[y.at] for r in tbl.rows)
    med = ys[len(ys) // 2]
    row = tbl.rows[idx]
    cur = row[y.at]
    print("goal %s: row %d = %s, typical (median) = %s" % (y.name, idx, cur, med))
    if cur <= med:
        print("Row is already at or under typical; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    tree = Tree(tbl, tbl.rows, lambda r: r[y.at])
    res = search(tbl, tree, row, med)
    if not res:
        print("No change found under typical with the surrogate model.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    cost, ch, p = res
    for k, v in ch.items():
        print("change %s: %s -> %s" % (k, row[tbl.cols.all[[c.name for c in tbl.cols.all].index(k)].at], v))
    print("predicted bill ~ %.4g (median %.4g)" % (p, med))
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
