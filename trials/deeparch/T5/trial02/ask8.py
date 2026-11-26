import sys, json
from itertools import combinations, product
from ezr import Tbl, Tree, csv


def load(path):
    t = Tbl(csv(path))
    return t


def pick(vals, k):
    u = sorted(set(vals))
    if len(u) <= k:
        return u
    return [u[int(i * (len(u) - 1) / (k - 1))] for i in range(k)]


def main(path, rn):
    t = load(path)
    g = t.cols.y[0].at
    ys = sorted(r[g] for r in t.rows)
    med = ys[len(ys) // 2]
    row = t.rows[rn]
    tree = Tree(t, t.rows, lambda r: r[g])
    xs = [c for c in t.cols.x]
    print("row %d cost %s, typical (median) %s" % (rn, row[g], med))
    if row[g] <= med:
        print("Already at or under typical; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    rng = {}
    for c in xs:
        v = [r[c.at] for r in t.rows if isinstance(r[c.at], (int, float))]
        rng[c.at] = (max(v) - min(v)) or 1 if v else 1
    cands = {}
    for c in xs:
        cands[c.at] = [v for v in pick([r[c.at] for r in t.rows], 20)
                       if v != row[c.at]]

    def gap(c, v):
        o = row[c.at]
        if isinstance(v, (int, float)) and isinstance(o, (int, float)):
            return abs(v - o) / rng[c.at]
        return 1.0

    best = None
    for k in (1, 2, 3):
        for combo in combinations(xs, k):
            lists = [cands[c.at] if k < 3 else pick(cands[c.at], 8)
                     for c in combo]
            for vals in product(*lists):
                new = list(row)
                for c, v in zip(combo, vals):
                    new[c.at] = v
                p = tree.leaf(t, new)
                if p < med:
                    cost = sum(gap(c, v) for c, v in zip(combo, vals))
                    if best is None or cost < best[0]:
                        best = (cost, combo, vals, p)
        if best:
            break
    changes = {}
    if best:
        for c, v in zip(best[1], best[2]):
            changes[c.name] = v
        print("Smallest change found (predicted cost %.3f < %s):" % (best[3], med))
    else:
        lows = [r for r in t.rows if r[g] < med]
        near = min(lows, key=lambda r: t.distx(r, row))
        for c in xs:
            if near[c.at] != row[c.at]:
                changes[c.name] = near[c.at]
        print("No small change found; moving to nearest cheaper config.")
    for k, v in changes.items():
        print("  %s: %s -> %s" % (k, row[t.cols.names.index(k)], v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
