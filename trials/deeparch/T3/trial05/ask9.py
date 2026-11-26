import sys
import json
import csv
import numpy as np


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(v):
    v = v.strip()
    if v == "?" or v == "":
        return np.nan
    try:
        return float(v)
    except ValueError:
        return np.nan


def build(header, rows):
    goal_idx = header.index("Aws-theano-")
    feat_idx = [i for i, h in enumerate(header) if i != goal_idx and not h.endswith("X")]
    X = np.array([[to_float(r[i]) if i < len(r) else np.nan for i in feat_idx] for r in rows])
    y = np.array([to_float(r[goal_idx]) if goal_idx < len(r) else np.nan for r in rows])
    return X, y, feat_idx


def strange_scores(X, y):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold

    n = len(y)
    ok = ~np.isnan(y)
    # impute features with column medians
    Xi = X.copy()
    for j in range(Xi.shape[1]):
        col = Xi[:, j]
        m = np.nanmedian(col) if not np.all(np.isnan(col)) else 0.0
        col[np.isnan(col)] = m
    ty = np.log(y) if np.all(y[ok] > 0) else y.copy()
    scores = np.zeros(n)
    idx = np.where(ok)[0]
    k = min(5, len(idx))
    resid = np.full(n, np.nan)
    if k >= 2:
        kf = KFold(n_splits=k, shuffle=True, random_state=0)
        for tr, te in kf.split(idx):
            model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
            model.fit(Xi[idx[tr]], ty[idx[tr]])
            resid[idx[te]] = ty[idx[te]] - model.predict(Xi[idx[te]])
    r = resid[~np.isnan(resid)]
    med = np.median(r) if len(r) else 0
    mad = np.median(np.abs(r - med)) * 1.4826 if len(r) else 1
    if mad == 0:
        mad = np.std(r) or 1.0
    scores = np.abs(np.nan_to_num(resid, nan=0.0) - med) / mad
    return scores, resid


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, y, _ = build(header, rows)
    scores, resid = strange_scores(X, y)
    order = np.argsort(-scores)
    top = [int(i) for i in order[:5]]
    print("Rows whose bill is most inconsistent with their settings")
    print("(out-of-fold random forest residual on log bill, robust z-score):")
    for i in top:
        print(f"row {i}: bill={y[i]}, z={scores[i]:.2f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
