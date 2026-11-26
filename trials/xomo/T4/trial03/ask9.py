import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from ask1 import load, goal_indices, to_float
from ask2 import feature_indices, build_features


def strangeness(header, rows):
    gi = goal_indices(header)
    fi = feature_indices(header, gi)
    X = build_features(header, rows, fi)
    N = len(rows)
    Y = np.array([[to_float(r[i]) if i < len(r) else None for i in gi] for r in rows],
                 dtype=float)
    complete = [n for n in range(N) if not np.isnan(Y[n]).any()]
    pred = np.full(Y.shape, np.nan)
    if len(complete) < 6 or X.shape[1] == 0:
        return gi, Y, pred, np.zeros(N)
    comp = np.array(complete)
    kf = KFold(n_splits=min(10, len(comp)), shuffle=True, random_state=0)
    for tr, te in kf.split(comp):
        m = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=1)
        m.fit(X[comp[tr]], Y[comp[tr]])
        pred[comp[te]] = m.predict(X[comp[te]])
    others = [n for n in range(N) if n not in set(complete)]
    if others:
        m = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=1)
        m.fit(X[comp], Y[comp])
        pred[others] = m.predict(X[others])
    R = Y - pred
    scale = np.zeros(len(gi))
    for k in range(len(gi)):
        r = R[comp, k]
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        if s <= 0:
            s = r.std() if r.std() > 0 else 1.0
        scale[k] = s
    Z = R / scale
    score = np.zeros(N)
    for n in range(N):
        ok = ~np.isnan(Z[n])
        score[n] = float(np.sqrt(np.mean(Z[n][ok] ** 2))) if ok.any() else 0.0
    return gi, Y, pred, score


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi, Y, pred, score = strangeness(header, rows)
    order = sorted(range(len(rows)), key=lambda n: (-score[n], n))
    top = order[:5]
    print("Plans whose goals least fit what the plan settings predict "
          "(cross-validated random-forest residuals, robustly scaled):")
    for n in top:
        parts = []
        for k, i in enumerate(gi):
            if np.isnan(Y[n][k]):
                continue
            parts.append(f"{header[i]}={Y[n][k]:g} (expected {pred[n][k]:.4g})")
        print(f"row {n}: strangeness={score[n]:.3f}  " + ", ".join(parts))
    print("RESULT " + json.dumps({"strange": [int(n) for n in top]}))


if __name__ == "__main__":
    main()
