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
    return header, rows


def to_float(s):
    try:
        return float(s)
    except Exception:
        return float("nan")


def build(header, rows):
    goal_idx = header.index("Aws-theano-")
    feat_idx = [i for i, h in enumerate(header)
                if i != goal_idx and not h.endswith("X")]
    X = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in feat_idx]
                  for r in rows], dtype=float)
    y = np.array([to_float(r[goal_idx]) if goal_idx < len(r) else float("nan")
                  for r in rows], dtype=float)
    return X, y


def run(path, subset=None):
    header, rows = load(path)
    X, y = build(header, rows)
    order = list(range(len(rows))) if subset is None else [i for i in subset if 0 <= i < len(rows)]
    flagged = []
    seen = []
    model = None
    thr = None
    since = 0
    warm = 20
    for i in order:
        if len(seen) >= warm:
            if model is None or since >= 5:
                idx = np.array(seen)
                Xt = X[idx]
                med = np.nanmedian(Xt, axis=0)
                med = np.where(np.isnan(med), 0, med)
                Xt = np.where(np.isnan(Xt), med, Xt)
                model = (RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                               random_state=0).fit(Xt, y[idx]), med)
                thr = np.quantile(y[idx], 0.3)
                since = 0
            m, med = model
            x = np.where(np.isnan(X[i]), med, X[i]).reshape(1, -1)
            if m.predict(x)[0] <= thr:
                flagged.append(i)
        if not np.isnan(y[i]):
            seen.append(i)
            since += 1
    return flagged


if __name__ == "__main__":
    path = sys.argv[1]
    subset = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    fl = run(path, subset)
    print(f"Flagged {len(fl)} configs as likely cheap (predicted among the lowest-bill quarter).")
    print("RESULT " + json.dumps({"flagged": fl}))
