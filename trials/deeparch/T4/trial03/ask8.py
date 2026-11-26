import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, find_goal, parse
from ask2 import goal_indices, feature_indices, build_features


def num(x):
    x = float(x)
    return int(x) if x.is_integer() else x


def grid(col, k=15):
    u = np.unique(col)
    if len(u) <= k:
        return u
    q = np.quantile(col, np.linspace(0, 1, k), method="nearest")
    return np.unique(q)


def search(path, r):
    header, rows = load(path)
    gi = find_goal(header)
    goals = goal_indices(header)
    fidx = feature_indices(header, goals)
    X = build_features(rows, fidx)
    known = dict(parse(rows, gi))
    ys = np.array(list(known.values()))
    median = float(np.median(ys))
    idx = list(known.keys())
    model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1)
    model.fit(X[idx], ys)

    cur = X[r].copy()
    base_pred = float(model.predict(cur.reshape(1, -1))[0])
    actual = known.get(r, base_pred)
    name = header[gi]
    print(f"Row {r}: bill {actual:.4f} vs typical (median) {median:.4f}.")
    if actual < median:
        print("This config is already under the typical bill; no change needed.")
        return {}

    rng = X.max(axis=0) - X.min(axis=0)
    rng[rng == 0] = 1.0
    cands = []  # per column list of (value, cost)
    for j in range(len(fidx)):
        g = grid(X[:, j])
        cands.append([(v, abs(v - cur[j]) / rng[j]) for v in g if v != cur[j]])

    def est(M):
        return actual + (model.predict(M) - base_pred)

    best = None  # (cost, ncols, changes dict j->v, est)
    # singles
    for j, cl in enumerate(cands):
        if not cl:
            continue
        M = np.tile(cur, (len(cl), 1))
        M[:, j] = [v for v, _ in cl]
        e = est(M)
        for (v, c), ee in zip(cl, e):
            if ee < median and (best is None or (1, c) < (best[1], best[0])):
                best = (c, 1, {j: v}, float(ee))
    fallback = None
    if best is None:
        for a in range(len(cands)):
            for b in range(a + 1, len(cands)):
                combos = [(va, vb, ca + cb) for va, ca in cands[a] for vb, cb in cands[b]]
                if not combos:
                    continue
                M = np.tile(cur, (len(combos), 1))
                M[:, a] = [t[0] for t in combos]
                M[:, b] = [t[1] for t in combos]
                e = est(M)
                for (va, vb, c), ee in zip(combos, e):
                    if ee < median and (best is None or c < best[0]):
                        best = (c, 2, {a: va, b: vb}, float(ee))
                    if fallback is None or ee < fallback[3]:
                        fallback = (c, 2, {a: va, b: vb}, float(ee))
    if best is None:
        best = fallback
    if best is None:
        print("No knob change found.")
        return {}
    changes = {}
    print(f"Smallest change found ({best[1]} knob(s)); estimated {name} about {best[3]:.4f} "
          f"(typical {median:.4f}):")
    for j, v in best[2].items():
        c = fidx[j]
        changes[header[c]] = num(v)
        print(f"  {header[c]}: {rows[r][c]} -> {num(v)}")
    return changes


def main():
    changes = search(sys.argv[1], int(sys.argv[2]))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
