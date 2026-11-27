import sys, json
from ezr import Tbl, csv


def knn_pred(X, y, q, k=5, skip=None):
    d = []
    for i, x in enumerate(X):
        if i == skip:
            continue
        d.append((sum((a - b) ** 2 for a, b in zip(x, q)), i))
    d.sort()
    near = d[:k]
    return sum(y[i] for _, i in near) / len(near)


def main():
    path = sys.argv[1]
    r = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    t = Tbl(csv(path))
    rows = t.rows
    ycol = t.cols.y[0].at
    xs = [c.at for c in t.cols.x]
    names = t.cols.names
    ys = sorted(row[ycol] for row in rows)
    med = ys[len(ys) // 2]
    row = rows[r]
    cost = row[ycol]
    print("median cost %.4g, row %d cost %.4g" % (med, r, cost))
    if cost <= med:
        print("Already at or under typical; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    lo = {a: min(x[a] for x in rows) for a in xs}
    hi = {a: max(x[a] for x in rows) for a in xs}
    rng = {a: (hi[a] - lo[a]) or 1 for a in xs}
    X = [[(x[a] - lo[a]) / rng[a] for a in xs] for x in rows]
    Y = [x[ycol] for x in rows]
    base = [(row[a] - lo[a]) / rng[a] for a in xs]

    def pred(chg):
        q = list(base)
        for a, v in chg.items():
            q[xs.index(a)] = (v - lo[a]) / rng[a]
        return knn_pred(X, Y, q, skip=r)

    cand = {}
    for a in xs:
        vals = sorted(set(x[a] for x in rows))
        if len(vals) > 20:
            vals = [vals[int(i * (len(vals) - 1) / 19)] for i in range(20)]
        cand[a] = [v for v in vals if v != row[a]]

    best = None
    for a in xs:
        for v in cand[a]:
            p = pred({a: v})
            if p < med:
                s = abs(v - row[a]) / rng[a]
                if best is None or s < best[0]:
                    best = (s, {a: v}, p)
    if best is None:
        for i, a in enumerate(xs):
            for b in xs[i + 1:]:
                for v in cand[a]:
                    for w in cand[b]:
                        p = pred({a: v, b: w})
                        if p < med:
                            s = abs(v - row[a]) / rng[a] + abs(w - row[b]) / rng[b]
                            if best is None or s < best[0]:
                                best = (s, {a: v, b: w}, p)
    if best is None:
        print("No small change found that gets under the median.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    chg = {names[a]: v for a, v in best[1].items()}
    print("Smallest change found (predicted cost %.4g):" % best[2])
    for k, v in chg.items():
        print("  %s: %s -> %s" % (k, row[names.index(k)], v))
    print("RESULT " + json.dumps({"changes": chg}))


if __name__ == "__main__":
    main()
