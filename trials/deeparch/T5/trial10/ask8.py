import sys, json, itertools
from ezr import Tbl, Tree, csv, the, adds, Num


def load(path):
    tbl = Tbl(csv(path))
    return tbl


def candidates(tbl, c, maxn=8):
    vals = sorted({r[c.at] for r in tbl.rows if r[c.at] != "?"})
    if len(vals) > maxn:
        step = (len(vals) - 1) / (maxn - 1)
        vals = [vals[round(i * step)] for i in range(maxn)]
    return vals


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    tbl = load(path)
    gi = tbl.cols.y[0].at
    ys = sorted(r[gi] for r in tbl.rows)
    n = len(ys)
    med = ys[n // 2] if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2
    row = tbl.rows[idx]
    print("median cost %.4g, row %d cost %.4g" % (med, idx, row[gi]))
    if row[gi] <= med:
        print("Row is already at or under the typical cost; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    the.maxd = 6
    tree = Tree(tbl, tbl.rows, Y=lambda r: r[gi])
    base_pred = tree.leaf(tbl, row)
    xs = tbl.cols.x
    rng = {}
    for c in xs:
        v = [r[c.at] for r in tbl.rows if r[c.at] != "?"]
        rng[c.at] = (max(v) - min(v)) or 1
    cands = {c.at: candidates(tbl, c) for c in xs}
    # include the model's own prediction noise: require clear margin
    target = med
    best = None
    for k in (1, 2, 3):
        found = []
        for cols in itertools.combinations(xs, k):
            lists = [[v for v in cands[c.at] if v != row[c.at]] for c in cols]
            for combo in itertools.product(*lists):
                t = list(row)
                cost = 0
                for c, v in zip(cols, combo):
                    t[c.at] = v
                    cost += abs(v - row[c.at]) / rng[c.at]
                p = tree.leaf(tbl, t)
                if p < target:
                    found.append((cost - 0.01 * (target - p) / (abs(med) + 1e-9), cost, p, cols, combo))
        if found:
            found.sort(key=lambda f: (f[0]))
            best = found[0]
            break
    if best is None:
        # fall back: nearest row under median
        good = [r for r in tbl.rows if r[gi] < med]
        r2 = min(good, key=lambda r: tbl.distx(row, r))
        ch = {c.name: r2[c.at] for c in xs if r2[c.at] != row[c.at]}
        print("Fallback: move to nearest cheaper config, cost %.4g" % r2[gi])
        print("RESULT " + json.dumps({"changes": ch}))
        return
    _, cost, p, cols, combo = best
    ch = {c.name: v for c, v in zip(cols, combo)}
    for c, v in zip(cols, combo):
        print("change %s: %s -> %s" % (c.name, row[c.at], v))
    print("predicted cost %.4g (median %.4g)" % (p, med))
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main()
