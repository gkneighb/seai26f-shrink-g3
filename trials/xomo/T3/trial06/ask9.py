import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def to_float(v):
    v = v.strip()
    if v == "?" or v == "":
        return np.nan
    try:
        return float(v)
    except ValueError:
        return np.nan


def analyse(path, show=None):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    header, data = load(path)
    n = len(data)
    cols = {}
    for j, h in enumerate(header):
        if h.endswith("X"):
            continue
        if not h[0].isupper():
            continue
        vals = np.array([to_float(r[j]) if j < len(r) else np.nan for r in data])
        if np.all(np.isnan(vals)):
            continue
        cols[h] = vals
    goals = [h for h in cols if h.endswith("-") or h.endswith("+")]
    inputs = [h for h in cols if h not in goals]

    def impute(v):
        v = v.copy()
        m = np.nanmedian(v) if not np.all(np.isnan(v)) else 0.0
        v[np.isnan(v)] = m
        return v

    X = np.column_stack([impute(cols[h]) for h in inputs])
    X = X[:, X.std(axis=0) > 0]
    total = np.zeros(n)
    per_goal = {}
    folds = max(2, min(5, n))
    for g in goals:
        y = cols[g]
        y = impute(y)
        yt = np.log1p(np.maximum(y, 0))
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                   random_state=0, n_jobs=1)
        lin = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        p1 = cross_val_predict(rf, X, yt, cv=folds)
        p2 = cross_val_predict(lin, X, yt, cv=folds)
        res = yt - (p1 + p2) / 2
        med = np.median(res)
        mad = np.median(np.abs(res - med)) * 1.4826
        if mad < 1e-9:
            mad = res.std() if res.std() > 0 else 1.0
        z = (res - med) / mad
        per_goal[g] = z
        total += np.minimum(z ** 2, 400)
    order = np.argsort(-total)
    top = [int(i) for i in order[:5]]

    print("Rows whose goal values fit their plan inputs worst "
          "(cross-validated prediction residuals, robust z-scores):")
    for i in top:
        detail = ", ".join(f"{g} z={per_goal[g][i]:+.1f}" for g in goals)
        print(f"row {i}: score={total[i]:.1f} ({detail})")
    if show:
        print("Requested rows:")
        for i in show:
            if 0 <= i < n:
                print(f"row {i}: score={total[i]:.1f}, rank={int(np.where(order == i)[0][0])}")
    print("RESULT " + json.dumps({"strange": top}))


def main():
    path = sys.argv[1]
    show = []
    for a in sys.argv[2:]:
        try:
            show.append(int(a))
        except ValueError:
            pass
    analyse(path, show)


if __name__ == "__main__":
    main()
