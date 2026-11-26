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
    goal = "Aws-theano-"
    gi = header.index(goal)
    feat_idx = [i for i, h in enumerate(header) if i != gi and not h.endswith("X")]
    X = np.full((len(rows), len(feat_idx)), np.nan)
    y = np.full(len(rows), np.nan)
    for r, row in enumerate(rows):
        for c, i in enumerate(feat_idx):
            try:
                v = row[i].strip()
                if v != "?" and v != "":
                    X[r, c] = float(v)
            except (ValueError, IndexError):
                pass
        try:
            v = row[gi].strip()
            if v != "?" and v != "":
                y[r] = float(v)
        except (ValueError, IndexError):
            pass
    return X, y


def run(path):
    X, y = load(path)
    n = len(y)
    flagged = []
    warm = 12
    model = None
    last_fit = -1
    med = np.zeros(X.shape[1])
    for t in range(n):
        known = [i for i in range(t) if not np.isnan(y[i])]
        if len(known) >= warm:
            if model is None or len(known) - last_fit >= 5:
                Xt = X[known]
                med = np.nanmedian(Xt, axis=0)
                med = np.where(np.isnan(med), 0.0, med)
                Xt = np.where(np.isnan(Xt), med, Xt)
                model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                              random_state=0, n_jobs=1)
                model.fit(Xt, y[known])
                last_fit = len(known)
            x = np.where(np.isnan(X[t]), med, X[t]).reshape(1, -1)
            pred = model.predict(x)[0]
            thr = np.quantile(y[known], 0.25)
            if pred <= thr:
                flagged.append(t)
    print(f"Rows seen: {n}; flagged as likely cheap (best quarter of bill): {len(flagged)}")
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
