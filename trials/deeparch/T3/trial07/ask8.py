import sys
import csv
import json
import itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_f(s):
    try:
        return float(s)
    except Exception:
        return np.nan


def fmt(v):
    v = float(v)
    return int(v) if v == int(v) else v


def fit_models(X, y):
    rf = RandomForestRegressor(n_estimators=300, random_state=0, min_samples_leaf=1)
    gb = GradientBoostingRegressor(random_state=0, n_estimators=200, max_depth=3)
    rf.fit(X, y)
    gb.fit(X, y)
    return lambda Z: 0.5 * rf.predict(Z) + 0.5 * gb.predict(Z)


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    names = header[:-1]
    tname = header[-1]
    X = np.array([[to_f(v) for v in r[:len(names)]] for r in rows], dtype=float)
    y = np.array([to_f(r[len(names)]) if len(r) > len(names) else np.nan for r in rows], dtype=float)

    med_all = np.nanmedian(y)
    # impute missing inputs with column medians
    colmed = np.nanmedian(X, axis=0)
    colmed = np.where(np.isnan(colmed), 0.0, colmed)
    Xi = np.where(np.isnan(X), colmed, X)

    cur = Xi[idx].copy()
    cur_cost = y[idx]
    print(f"Row {idx}: {tname} = {cur_cost:.6g}; typical (median) = {med_all:.6g}")
    if not np.isnan(cur_cost) and cur_cost <= med_all:
        print("This config is already at or below the typical cost; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    ok = ~np.isnan(y)
    model = fit_models(Xi[ok], y[ok])
    base_pred = model(cur.reshape(1, -1))[0]
    if np.isnan(cur_cost):
        cur_cost = base_pred

    ranges = np.nanmax(Xi, axis=0) - np.nanmin(Xi, axis=0)
    ranges = np.where(ranges == 0, 1.0, ranges)
    vals = [sorted(set(Xi[:, j].tolist())) for j in range(len(names))]
    cands = [[v for v in vals[j] if v != cur[j]] for j in range(len(names))]

    best = None
    fallback = None
    for k in (1, 2, 3):
        pool = []
        for cols in itertools.combinations(range(len(names)), k):
            for combo in itertools.product(*[cands[j] for j in cols]):
                pool.append((cols, combo))
        if not pool:
            continue
        Z = np.tile(cur, (len(pool), 1))
        for i, (cols, combo) in enumerate(pool):
            for j, v in zip(cols, combo):
                Z[i, j] = v
        est = cur_cost + (model(Z) - base_pred)
        dist = np.array([sum(abs(v - cur[j]) / ranges[j] for j, v in zip(c, cb)) for c, cb in pool])
        good = np.where(est < med_all)[0]
        if len(good):
            i = good[np.argmin(dist[good])]
            best = (pool[i], est[i])
            break
        i = int(np.argmin(est))
        if fallback is None or est[i] < fallback[1]:
            fallback = (pool[i], est[i])

    if best is None:
        best = fallback
        print("No change of up to 3 knobs is predicted to get under the typical cost; "
              "showing the best achievable.")
    if best is None:
        print("No alternative values found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    (cols, combo), est = best
    changes = {names[j]: fmt(v) for j, v in zip(cols, combo)}
    for j, v in zip(cols, combo):
        print(f"Change {names[j]}: {fmt(cur[j])} -> {fmt(v)}")
    print(f"Estimated new {tname}: {est:.6g} (typical {med_all:.6g}); "
          f"{len(changes)} knob(s) changed. Estimate comes from a surrogate model.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
