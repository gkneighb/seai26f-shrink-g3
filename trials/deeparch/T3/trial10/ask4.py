import sys
import csv
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(v):
    try:
        v = v.strip()
        if v == "?" or v == "":
            return np.nan
        return float(v)
    except Exception:
        return np.nan


def build(header, rows):
    goal_idx = header.index("Aws-theano-")
    feat_idx = [i for i, h in enumerate(header)
                if i != goal_idx and not h.endswith("X")]
    X = np.array([[to_float(r[i]) if i < len(r) else np.nan for i in feat_idx]
                  for r in rows], dtype=float)
    y = np.array([to_float(r[goal_idx]) if goal_idx < len(r) else np.nan
                  for r in rows], dtype=float)
    return X, y


def impute(X, med):
    X = X.copy()
    mask = np.isnan(X)
    X[mask] = np.take(med, np.where(mask)[1])
    return X


def run(path):
    header, rows = load(path)
    X, y = build(header, rows)
    n = len(rows)
    warm = 15
    flagged = []
    model = None
    med = None
    last_fit = -1
    for i in range(n):
        known = np.where(~np.isnan(y[:i]))[0]
        if len(known) >= warm:
            if model is None or i - last_fit >= max(1, len(known) // 15):
                Xk = X[known]
                med = np.nanmedian(Xk, axis=0)
                med = np.where(np.isnan(med), 0.0, med)
                model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                              random_state=0, n_jobs=-1)
                model.fit(impute(Xk, med), y[known])
                last_fit = i
            thr = np.quantile(y[known], 0.25)
            pred = model.predict(impute(X[i:i + 1], med))[0]
            if pred <= thr:
                flagged.append(i)
    print(f"Rows seen: {n}; flagged as likely cheap (best quarter): {len(flagged)}")
    if flagged:
        vals = y[flagged]
        vals = vals[~np.isnan(vals)]
        if len(vals):
            print(f"Mean bill of flagged rows: {vals.mean():.4g}; overall mean: {np.nanmean(y):.4g}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
