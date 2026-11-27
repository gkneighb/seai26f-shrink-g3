import sys, csv, json, itertools
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def tofloat(s):
    try:
        return float(s)
    except Exception:
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    ridx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    goal = header.index("Aws-theano-")
    inputs = [i for i in range(len(header)) if i != goal]
    y_all = np.array([tofloat(r[goal]) if tofloat(r[goal]) is not None else np.nan for r in rows])
    median = float(np.nanmedian(y_all))

    # numeric encoding of inputs (symbols whose values are numeric-looking)
    X = np.full((len(rows), len(inputs)), np.nan)
    for j, c in enumerate(inputs):
        vals = [r[c] for r in rows]
        nums = [tofloat(v) for v in vals]
        if all(n is not None for n in nums if True) or True:
            for i, n in enumerate(nums):
                if n is not None:
                    X[i, j] = n
        col = X[:, j]
        med = np.nanmedian(col) if not np.all(np.isnan(col)) else 0.0
        X[np.isnan(col), j] = med

    ok = ~np.isnan(y_all)
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.model_selection import cross_val_predict
    Xt, yt = X[ok], y_all[ok]
    models = [RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1, min_samples_leaf=1),
              GradientBoostingRegressor(random_state=0, n_estimators=300, max_depth=3, learning_rate=0.05)]
    rmse = 0.0
    try:
        cvp = np.mean([cross_val_predict(m, Xt, yt, cv=5) for m in models], axis=0)
        rmse = float(np.sqrt(np.mean((cvp - yt) ** 2)))
    except Exception:
        pass
    for m in models:
        m.fit(Xt, yt)

    def predict(A):
        return np.mean([m.predict(A) for m in models], axis=0)

    cur = X[ridx].copy()
    cur_cost = y_all[ridx]
    print(f"Row {ridx}: cost {cur_cost:.4g}; typical (median) cost {median:.4g}; "
          f"surrogate CV RMSE {rmse:.3g}")
    if not np.isnan(cur_cost) and cur_cost <= median:
        print("This config is already at or below the typical cost; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    cands = [np.unique(X[:, j]) for j in range(len(inputs))]
    span = [max(c.max() - c.min(), 1e-12) if len(c) > 1 else 1.0 for c in cands]

    def search(margin):
        for k in (1, 2, 3):
            best = None
            for cols in itertools.combinations(range(len(inputs)), k):
                lists = [[v for v in cands[j] if v != cur[j]] for j in cols]
                if any(len(l) == 0 for l in lists):
                    continue
                combos = list(itertools.product(*lists))
                A = np.tile(cur, (len(combos), 1))
                dist = np.zeros(len(combos))
                for n, j in enumerate(cols):
                    vals = np.array([c[n] for c in combos])
                    A[:, j] = vals
                    dist += np.abs(vals - cur[j]) / span[j]
                p = predict(A)
                good = np.where(p < median - margin)[0]
                if len(good):
                    g = good[np.argmin(dist[good])]
                    if best is None or dist[g] < best[0]:
                        best = (dist[g], cols, A[g], p[g])
            if best is not None:
                return best
        return None

    res = None
    for margin in (0.25 * rmse, 0.0):
        res = search(margin)
        if res is not None:
            break
    if res is None:
        print("No small change found that brings the predicted cost under typical.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    _, cols, a, p = res
    changes = {}
    for j in cols:
        v = a[j]
        v = int(v) if float(v).is_integer() else float(v)
        old = cur[j]
        old = int(old) if float(old).is_integer() else float(old)
        changes[header[inputs[j]]] = v
        print(f"Change {header[inputs[j]]}: {old} -> {v}")
    print(f"Predicted cost after change: {p:.4g} (typical {median:.4g})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
