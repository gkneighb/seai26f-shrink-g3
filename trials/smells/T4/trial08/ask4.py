import sys
import json

import numpy as np

from ask1 import load
from ask2 import build, to_num


def run(path, warm=12, refit=5):
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(path)
    goals, feats, X, get = build(header, rows)
    n = len(rows)
    X = np.asarray(X, float) if feats else np.zeros((n, 0))
    y = []
    for r in rows:
        s = 0.0
        for g in goals:
            v = to_num(get(r, g))
            if v is not None and v > 0:
                s += 1.0
        y.append(s)
    y = np.asarray(y)
    flagged = []
    preds = []
    model = None
    last_fit = -1
    for i in range(n):
        if i < warm or X.shape[1] == 0:
            continue
        if model is None or i - last_fit >= refit:
            model = RandomForestRegressor(n_estimators=100, random_state=0,
                                          min_samples_leaf=2, n_jobs=1)
            model.fit(X[:i], y[:i])
            last_fit = i
        p = float(model.predict(X[i:i + 1])[0])
        if len(preds) >= 5:
            thr = np.quantile(preds, 0.75)
            if p >= thr and p > 0:
                flagged.append(i)
        preds.append(p)
    return flagged, y


def main():
    flagged, y = run(sys.argv[1])
    print("Flagged worst offenders as they arrived (row numbers, 0-based):")
    for i in flagged:
        print(f"row {i}")
    if flagged:
        hit = float(np.mean([y[i] for i in flagged]))
        print(f"Mean smell labels among flagged rows: {hit:.2f} (overall {float(np.mean(y)):.2f})")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
