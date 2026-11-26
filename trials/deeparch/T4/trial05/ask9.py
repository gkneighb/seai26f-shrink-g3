import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL, build


def strange(path, k=5):
    header, rows = load(path)
    gi, feat_idx = build(header, rows)
    idx, X, y = [], [], []
    for i, r in enumerate(rows):
        if len(r) <= gi:
            continue
        v = to_float(r[gi])
        if v is None:
            continue
        idx.append(i)
        X.append([np.nan if (k2 >= len(r) or to_float(r[k2]) is None) else to_float(r[k2])
                  for k2 in feat_idx])
        y.append(v)
    if len(y) < 5:
        return [], {}
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold

    n = len(y)
    pred = np.zeros(n)
    folds = min(10, n)
    for tr, te in KFold(folds, shuffle=True, random_state=0).split(X):
        m = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=2, n_jobs=1)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    resid = y - pred
    scale = np.median(np.abs(resid - np.median(resid))) * 1.4826
    if scale == 0:
        scale = resid.std() or 1.0
    score = np.abs(resid - np.median(resid)) / scale
    order = np.argsort(-score)[:k]
    out = [idx[j] for j in order]
    info = {idx[j]: (y[j], pred[j], score[j]) for j in order}
    return out, info


def main():
    path = sys.argv[1]
    out, info = strange(path)
    print("Rows whose bill fits their settings worst (out-of-fold forest prediction vs actual):")
    for i in out:
        a, p, s = info[i]
        print(f"row {i}: actual bill {a:.4g}, expected from settings {p:.4g}, robust score {s:.1f}")
    print("RESULT " + json.dumps({"strange": out}))


if __name__ == "__main__":
    main()
