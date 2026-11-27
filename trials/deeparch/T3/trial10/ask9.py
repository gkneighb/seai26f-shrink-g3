import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def build(header, rows):
    # all feature columns are numeric (upper/lower case rule: names are lowercase except goal)
    # Treat every column as numeric where parseable; goal is last column.
    n = len(rows)
    m = len(header)
    X = np.full((n, m), np.nan)
    for i, r in enumerate(rows):
        for j in range(m):
            if j < len(r):
                v = r[j].strip()
                if v == "?" or v == "":
                    continue
                try:
                    X[i, j] = float(v)
                except ValueError:
                    pass
    return X


def score_rows(X, goal_idx):
    from sklearn.ensemble import RandomForestRegressor
    n, m = X.shape
    y = X[:, goal_idx]
    feat_idx = [j for j in range(m) if j != goal_idx]
    F = X[:, feat_idx].copy()
    # impute features with median
    for j in range(F.shape[1]):
        col = F[:, j]
        mask = np.isnan(col)
        if mask.all():
            F[:, j] = 0
        elif mask.any():
            col[mask] = np.nanmedian(col)
    valid = ~np.isnan(y)
    resid = np.zeros(n)
    # out-of-fold predictions
    idx = np.where(valid)[0]
    rng = np.random.RandomState(0)
    perm = rng.permutation(idx)
    k = 5
    folds = np.array_split(perm, k)
    for f in folds:
        train = np.setdiff1d(idx, f)
        model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1,
                                      min_samples_leaf=2)
        model.fit(F[train], y[train])
        resid[f] = y[f] - model.predict(F[f])
    # robust scaling
    med = np.median(resid[valid])
    mad = np.median(np.abs(resid[valid] - med)) * 1.4826
    if mad == 0:
        mad = np.std(resid[valid]) or 1.0
    z = np.abs(resid - med) / mad
    z[~valid] = -1
    return z, resid


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X = build(header, rows)
    goal_idx = header.index("Aws-theano-") if "Aws-theano-" in header else len(header) - 1
    z, resid = score_rows(X, goal_idx)
    order = np.argsort(-z, kind="stable")
    top = [int(i) for i in order[:5]]
    if len(sys.argv) > 2:
        pass
    print("Rows whose bill is least consistent with their settings "
          "(out-of-fold random forest residuals, robust z-score):")
    for i in top:
        print(f"row {i}: bill={X[i, goal_idx]:.4g}, residual={resid[i]:.4g}, z={z[i]:.2f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
