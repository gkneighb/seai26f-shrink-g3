import sys
import csv
import json
import itertools
import math


def load(path):
    import numpy as np
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return np, header, rows


def build(np, header, rows):
    inputs, goals = [], {}
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals[h] = i
        elif h[0].isupper() and h != "DATA":
            inputs.append(i)
    n = len(rows)
    X = np.full((n, len(inputs)), np.nan)
    for r, row in enumerate(rows):
        for c, i in enumerate(inputs):
            try:
                v = row[i].strip()
                if v != "?":
                    X[r, c] = float(v)
            except (ValueError, IndexError):
                pass
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    for c in range(X.shape[1]):
        X[np.isnan(X[:, c]), c] = med[c]
    ri = goals["RISKS-"]
    y = np.array([float(r[ri]) if r[ri].strip() != "?" else np.nan for r in rows])
    return inputs, X, y


def candidates(col, k=10):
    import numpy as np
    u = np.unique(col)
    if len(u) > k:
        u = np.unique(np.quantile(col, np.linspace(0, 1, k + 1)))
    return list(u)


def main():
    path = sys.argv[1]
    np, header, rows = load(path)
    inputs, X, y = build(np, header, rows)
    ok = ~np.isnan(y)
    names = [header[i] for i in inputs]
    n = len(rows)
    order = np.argsort(-np.where(ok, y, -np.inf), kind="stable")
    q = int(math.ceil(ok.sum() / 4.0))
    top = order[:q]
    cutoff = y[top].min()
    if len(sys.argv) > 2:
        row = int(sys.argv[2])
    else:
        row = int(top[0])

    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=150, random_state=1, min_samples_leaf=2, n_jobs=-1)
    model.fit(X[ok], y[ok])

    base = X[row].copy()
    base_pred = float(model.predict(base[None, :])[0])
    actual = y[row]
    print(f"Row {row}: RISKS- = {actual}; riskiest quarter starts at RISKS- >= {cutoff} ({q} of {n} rows).")
    print(f"Model-predicted risk for this plan: {base_pred:.3f}")

    rng = X.max(axis=0) - X.min(axis=0)
    rng[rng == 0] = 1.0
    cands = [[v for v in candidates(X[:, c]) if v != base[c]] for c in range(len(names))]
    # target: predicted risk below the cutoff
    target = cutoff
    best = None
    imp = model.feature_importances_
    colorder = list(np.argsort(-imp))

    for k in (1, 2, 3):
        cols = colorder if k < 3 else colorder[:12]
        trials, meta = [], []
        for combo in itertools.combinations(cols, k):
            for vals in itertools.product(*[cands[c] for c in combo]):
                x = base.copy()
                dist = 0.0
                for c, v in zip(combo, vals):
                    x[c] = v
                    dist += abs(v - base[c]) / rng[c]
                trials.append(x)
                meta.append((dist, combo, vals))
        if not trials:
            continue
        pred = model.predict(np.array(trials))
        feas = [(meta[i][0], i) for i in range(len(trials)) if pred[i] < target]
        if feas:
            d, i = min(feas)
            best = (meta[i], float(pred[i]))
            break

    changes = {}
    if best:
        (dist, combo, vals), p = best
        for c, v in zip(combo, vals):
            v = float(v)
            changes[names[c]] = int(v) if v == int(v) else v
            print(f"Change {names[c]} from {base[c]:g} to {v:g}")
        print(f"Predicted risk after change: {p:.3f} (below quarter cutoff {cutoff})")
    else:
        print("No small change found that leaves the riskiest quarter.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
