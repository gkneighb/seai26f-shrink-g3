import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from ask1 import load, goal_indices, to_float
from ask2 import build_features


def strange(path):
    header, data = load(path)
    gi = goal_indices(header)
    X = build_features(header, data)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xf = np.where(np.isnan(X), med, X)
    idx, Y = [], []
    for n, r in enumerate(data):
        v = [to_float(r[i]) if i < len(r) else None for i in gi]
        if all(x is not None for x in v):
            idx.append(n)
            Y.append(v)
    idx = np.array(idx)
    Y = np.array(Y, dtype=float)
    sd = Y.std(axis=0)
    sd[sd == 0] = 1.0
    pred = np.zeros_like(Y)
    kf = KFold(n_splits=min(10, len(idx)), shuffle=True, random_state=1)
    for tr, te in kf.split(idx):
        m = RandomForestRegressor(n_estimators=100, random_state=1, min_samples_leaf=2, n_jobs=-1)
        m.fit(Xf[idx[tr]], Y[tr])
        pred[te] = m.predict(Xf[idx[te]])
    z = (Y - pred) / sd
    score = np.sqrt((z ** 2).mean(axis=1))
    order = np.argsort(-score, kind="mergesort")
    return header, gi, idx, Y, pred, score, order


def main():
    header, gi, idx, Y, pred, score, order = strange(sys.argv[1])
    top = order[:5]
    print("Plans whose goals least fit their inputs (out-of-fold random forest residuals, "
          "normalised by goal spread):")
    rows = []
    for k in top:
        n = int(idx[k])
        rows.append(n)
        d = ", ".join(f"{header[i]}={Y[k][j]:g} (expected {pred[k][j]:.3g})" for j, i in enumerate(gi))
        print(f"row {n}: strangeness={score[k]:.3f}  {d}")
    print("RESULT " + json.dumps({"strange": rows}))


if __name__ == "__main__":
    main()
