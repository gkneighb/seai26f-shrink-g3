import sys, json, itertools
import numpy as np
from ezr import csv


def gini(p):
    return 2 * p * (1 - p)


def build(X, y, depth, minleaf=5):
    n = len(y)
    p = float(y.mean()) if n else 0.0
    if depth == 0 or n < 2 * minleaf or p in (0.0, 1.0):
        return ("leaf", p)
    best = None
    g0 = gini(p)
    for j in range(X.shape[1]):
        col = X[:, j]
        u = np.unique(col)
        if len(u) < 2:
            continue
        if len(u) > 30:
            u = np.unique(np.quantile(col, np.linspace(0, 1, 31)))
        for t in u[:-1]:
            m = col <= t
            a = int(m.sum())
            b = n - a
            if a < minleaf or b < minleaf:
                continue
            g = g0 - (a * gini(y[m].mean()) + b * gini(y[~m].mean())) / n
            if best is None or g > best[0]:
                best = (g, j, float(t), m)
    if best is None or best[0] <= 1e-9:
        return ("leaf", p)
    _, j, t, m = best
    return (j, t, build(X[m], y[m], depth - 1, minleaf),
            build(X[~m], y[~m], depth - 1, minleaf))


def predict(tr, x):
    while tr[0] != "leaf":
        j, t, l, r = tr
        tr = l if x[j] <= t else r
    return tr[1]


def thresholds(tr, out):
    if tr[0] == "leaf":
        return
    j, t, l, r = tr
    out.setdefault(j, set()).add(t)
    thresholds(l, out)
    thresholds(r, out)


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def main(path, picks=None):
    src = list(csv(path))
    names, rows = src[0], src[1:]
    row_i = int(picks[0])
    xs = [i for i, s in enumerate(names) if not s.endswith(("+", "-", "X"))]
    ys = [i for i, s in enumerate(names) if s.endswith(("+", "-"))]
    xs = [i for i in xs if any(isnum(r[i]) for r in rows)]

    def num(v):
        return float(v) if isnum(v) else 0.0

    lab = [r for r in rows if all(isnum(r[i]) for i in ys)]
    X = np.array([[num(r[i]) for i in xs] for r in lab], dtype=float)
    trees = []
    for g in ys:
        y = np.array([1.0 if r[g] else 0.0 for r in lab])
        trees.append(build(X, y, 6))
    allX = np.array([[num(r[i]) for i in xs] for r in rows], dtype=float)
    sd = allX.std(axis=0) + 1e-9
    uniq = [np.unique(allX[:, j]) for j in range(len(xs))]

    row = rows[row_i]
    x0 = [num(row[i]) for i in xs]

    def total(x):
        return [predict(t, x) for t in trees]

    def ok(x):
        return all(p < 0.5 for p in total(x))

    th = {}
    for t in trees:
        thresholds(t, th)
    cands = {}
    for j, ts in th.items():
        vs = set()
        for t in ts:
            lo = uniq[j][uniq[j] <= t]
            hi = uniq[j][uniq[j] > t]
            if len(lo): vs.add(float(lo[-1]))
            if len(hi): vs.add(float(hi[0]))
        vs.add(float(uniq[j][0]))
        vs.discard(x0[j])
        cands[j] = sorted(vs)

    print("Row %d: current model risk (LM, FE) = %s" % (
        row_i, ", ".join("%.2f" % p for p in total(x0))))
    best = None
    if ok(x0):
        best = {}
    else:
        cols = sorted(cands)
        for size in (1, 2, 3):
            found = None
            for combo in itertools.combinations(cols, size):
                for vals in itertools.product(*[cands[j] for j in combo]):
                    x = list(x0)
                    for j, v in zip(combo, vals):
                        x[j] = v
                    if ok(x):
                        cost = sum(abs(v - x0[j]) / sd[j] for j, v in zip(combo, vals))
                        if found is None or cost < found[0]:
                            found = (cost, dict(zip(combo, vals)))
            if found:
                best = found[1]
                break
        if best is None:
            x = list(x0)
            best = {}
            for _ in range(8):
                if ok(x):
                    break
                move = None
                for j in cols:
                    for v in cands[j]:
                        z = list(x)
                        z[j] = v
                        s = sum(total(z))
                        if move is None or s < move[0]:
                            move = (s, j, v)
                if move is None:
                    break
                x[move[1]] = move[2]
                best[move[1]] = move[2]
    changes = {}
    for j, v in best.items():
        v = int(v) if v == int(v) else round(v, 4)
        changes[names[xs[j]]] = v
    if changes:
        print("Smallest change that should un-flag it:")
        for k, v in changes.items():
            print("  set %s: %s -> %s" % (k, row[names.index(k)], v))
    else:
        print("No input change found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
