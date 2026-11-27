import sys
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    goal_idx = header.index("Aws-theano-")
    feat_idx = [i for i, h in enumerate(header) if i != goal_idx and not h.endswith("X")]
    X = np.full((len(rows), len(feat_idx)), np.nan)
    y = np.full(len(rows), np.nan)
    for n, row in enumerate(rows):
        for j, i in enumerate(feat_idx):
            try:
                X[n, j] = float(row[i])
            except (ValueError, IndexError):
                pass
        try:
            y[n] = float(row[goal_idx])
        except (ValueError, IndexError):
            pass
    return X, y


def run(path, subset=None):
    X, y = load(path)
    order = list(range(len(y))) if subset is None else sorted(subset)
    flagged = []
    seen_X, seen_y = [], []
    model = None
    last_fit = 0
    warm = 12
    for n in order:
        xi = np.nan_to_num(X[n], nan=0.0)
        if len(seen_y) >= warm:
            cnt = len(seen_y)
            if model is None or cnt < 60 and cnt != last_fit or cnt - last_fit >= 10:
                model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                              random_state=0, n_jobs=-1)
                model.fit(np.array(seen_X), np.array(seen_y))
                last_fit = cnt
            pred = model.predict(xi.reshape(1, -1))[0]
            thr = np.quantile(seen_y, 0.25)
            if pred <= thr:
                flagged.append(n)
        if not np.isnan(y[n]):
            seen_X.append(xi)
            seen_y.append(y[n])
    return flagged, y


def main():
    path = sys.argv[1]
    subset = [int(a) for a in sys.argv[2:]] or None
    flagged, y = run(path, subset)
    good = y[~np.isnan(y)]
    print(f"Flagged {len(flagged)} configs as likely cheap (predicted bottom quarter of bill).")
    if len(good) and flagged:
        fy = y[flagged]
        fy = fy[~np.isnan(fy)]
        if len(fy):
            print(f"Mean bill of flagged: {fy.mean():.4g} vs overall {good.mean():.4g}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
