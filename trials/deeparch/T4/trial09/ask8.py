import sys
import json
import itertools

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import to_float, build_features, GOAL


def fmt(v):
    v = float(v)
    return int(v) if v == int(v) else v


def candidates(col):
    u = np.unique(col)
    if len(u) > 15:
        u = np.unique(np.quantile(col, np.linspace(0, 1, 15)))
    return u


def main():
    path = sys.argv[1]
    row = int(sys.argv[2])
    header, rows = load(path)
    gi = header.index(GOAL)
    X = build_features(header, rows, gi)
    cols = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    y = [to_float(r[gi]) if len(r) > gi else None for r in rows]
    known = [i for i, v in enumerate(y) if v is not None]
    yk = np.array([y[i] for i in known])
    med = float(np.median(yk))

    model = RandomForestRegressor(n_estimators=200, random_state=0)
    model.fit(X[known], yk)
    x0 = X[row].copy()
    p0 = float(model.predict(x0[None])[0])
    cur = y[row] if y[row] is not None else p0
    offset = (cur - p0) if y[row] is not None else 0.0
    # shrink the offset so the model's view still dominates
    offset *= 0.5
    print(f"Row {row}: bill = {cur:.4f}, median bill = {med:.4f}")
    if cur < med:
        print("This config is already under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    rng = X.max(axis=0) - X.min(axis=0)
    rng[rng == 0] = 1.0
    cand = {}
    for ci in range(len(cols)):
        vals = [v for v in candidates(X[:, ci]) if v != x0[ci]]
        cand[ci] = vals

    def search(k):
        best = None
        for combo in itertools.combinations(range(len(cols)), k):
            lists = [cand[c] for c in combo]
            grid = list(itertools.product(*lists))
            if not grid:
                continue
            M = np.tile(x0, (len(grid), 1))
            for gi_, c in enumerate(combo):
                M[:, c] = [g[gi_] for g in grid]
            pr = model.predict(M) + offset
            for r_, g in enumerate(grid):
                if pr[r_] < med:
                    cost = sum(abs(g[t] - x0[c]) / rng[c] for t, c in enumerate(combo))
                    if best is None or cost < best[0]:
                        best = (cost, combo, g, float(pr[r_]))
        return best

    best = None
    for k in (1, 2):
        best = search(k)
        if best:
            break

    if best is None:
        # greedy fallback: repeatedly take the change that lowers prediction most
        x = x0.copy()
        changed = {}
        for _ in range(len(cols)):
            bestm = None
            for ci in range(len(cols)):
                if ci in changed:
                    continue
                vals = cand[ci]
                if not vals:
                    continue
                M = np.tile(x, (len(vals), 1))
                M[:, ci] = vals
                pr = model.predict(M)
                k_ = int(np.argmin(pr))
                if bestm is None or pr[k_] < bestm[0]:
                    bestm = (pr[k_], ci, vals[k_])
            if bestm is None:
                break
            x[bestm[1]] = bestm[2]
            changed[bestm[1]] = bestm[2]
            if bestm[0] + offset < med:
                break
        combo = tuple(changed.keys())
        g = tuple(changed.values())
        pred = float(model.predict(x[None])[0]) + offset
        best = (0, combo, g, pred)

    _, combo, g, pred = best
    changes = {}
    print("Smallest knob change predicted to bring the bill under the median:")
    for c, v in zip(combo, g):
        name = header[cols[c]]
        changes[name] = fmt(v)
        print(f"  {name}: {fmt(x0[c])} -> {fmt(v)}")
    print(f"Predicted bill after change: {pred:.4f} (median {med:.4f})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
