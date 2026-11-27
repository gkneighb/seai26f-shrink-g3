import sys
import csv
import json
import itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r]
    return header, data


def main(path, idx):
    header, data = load(path)
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    risk_i = header.index("RISKS-")
    inputs = [i for i, h in enumerate(header)
              if i not in goals and not h.endswith("X")]
    isnum = {i: header[i][0].isupper() for i in inputs}

    n = len(data)
    cols = {}
    cats = {}
    for i in inputs:
        raw = [r[i].strip() if i < len(r) else "?" for r in data]
        if isnum[i]:
            vals = [float(v) if v != "?" else np.nan for v in raw]
            arr = np.array(vals, float)
            med = np.nanmedian(arr) if not np.all(np.isnan(arr)) else 0.0
            arr[np.isnan(arr)] = med
            cols[i] = arr
        else:
            known = [v for v in raw if v != "?"]
            levels = sorted(set(known))
            mode = max(levels, key=known.count) if levels else "?"
            raw = [v if v != "?" else mode for v in raw]
            cats[i] = sorted(set(raw))
            cols[i] = np.array([cats[i].index(v) for v in raw], float)
    X = np.column_stack([cols[i] for i in inputs])
    y = []
    for r in data:
        try:
            y.append(float(r[risk_i]))
        except ValueError:
            y.append(np.nan)
    y = np.array(y)
    ok = ~np.isnan(y)

    order = np.argsort(-y[ok])
    q = max(1, int(round(ok.sum() / 4)))
    cutoff = y[ok][order[q - 1]]  # lowest risk inside riskiest quarter

    model = RandomForestRegressor(n_estimators=200, random_state=1, n_jobs=-1)
    model.fit(X[ok], y[ok])

    x0 = X[idx].copy()
    cur = y[idx]
    print(f"Riskiest quarter: RISKS- >= {cutoff:.4g} ({q} of {ok.sum()} rows).")
    print(f"Row {idx} has RISKS- = {cur:.4g}.")
    if not cur >= cutoff:
        print("This row is not in the riskiest quarter; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    imp = model.feature_importances_
    top = list(np.argsort(-imp)[:8])
    rng = X.max(0) - X.min(0)
    rng[rng == 0] = 1.0
    cand = {}
    for j in top:
        u = np.unique(X[:, j])
        if len(u) > 8:
            u = np.unique(np.quantile(X[:, j], np.linspace(0, 1, 9)))
        cand[j] = [v for v in u if v != x0[j]]

    best = None
    fallback = None
    for k in (1, 2, 3):
        for combo in itertools.combinations(top, k):
            grids = list(itertools.product(*[cand[j] for j in combo]))
            if not grids:
                continue
            M = np.tile(x0, (len(grids), 1))
            cost = np.zeros(len(grids))
            for c, j in enumerate(combo):
                vals = np.array([g[c] for g in grids])
                M[:, j] = vals
                cost += np.abs(vals - x0[j]) / rng[j]
            p = model.predict(M)
            for t in range(len(grids)):
                if p[t] < cutoff:
                    if best is None or cost[t] < best[0]:
                        best = (cost[t], combo, grids[t], p[t])
                if fallback is None or p[t] < fallback[3]:
                    fallback = (cost[t], combo, grids[t], p[t])
        if best is not None:
            break
    if best is None:
        best = fallback
        print("No change found that surely exits the quarter; best effort:")
    cost, combo, vals, pred = best
    changes = {}
    for j, v in zip(combo, vals):
        col = inputs[j]
        name = header[col]
        if isnum[col]:
            v = float(v)
            if v == int(v):
                v = int(v)
            changes[name] = v
        else:
            changes[name] = cats[col][int(v)]
        old = data[idx][col]
        print(f"Change {name}: {old} -> {changes[name]}")
    print(f"Model-predicted RISKS- after change: {pred:.4g} (cutoff {cutoff:.4g}).")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        sys.exit(1)
    main(sys.argv[1], int(sys.argv[2]))
