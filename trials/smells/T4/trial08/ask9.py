import sys
import json

import numpy as np

from ask1 import load
from ask2 import build


def strange(path, k=5):
    from sklearn.ensemble import IsolationForest
    header, rows = load(path)
    goals, feats, X, get = build(header, rows)
    X = np.asarray(X, float)
    n = len(rows)
    if n == 0 or X.shape[1] == 0:
        return [], {}, feats, X
    keep = [j for j in range(X.shape[1]) if X[:, j].max() != X[:, j].min()]
    Z = X[:, keep]
    med = np.median(Z, axis=0)
    q1, q3 = np.percentile(Z, [25, 75], axis=0)
    scale = q3 - q1
    sd = Z.std(axis=0)
    scale = np.where(scale > 0, scale, np.where(sd > 0, sd, 1.0))
    R = (Z - med) / scale
    m = IsolationForest(n_estimators=500, random_state=0, n_jobs=1)
    m.fit(R)
    s = -m.score_samples(R)
    order = sorted(range(n), key=lambda i: (-s[i], i))[:k]
    why = {}
    for i in order:
        d = np.abs(R[i])
        top = np.argsort(-d)[:3]
        why[i] = [(feats[keep[t]], X[i, keep[t]], med[t]) for t in top]
    return order, why, feats, s


def main():
    order, why, feats, s = strange(sys.argv[1])
    print("Methods least like the rest of the codebase (most anomalous first).")
    print("Based on metrics only (goal labels ignored); unusual metric profiles")
    print("such as extreme size/complexity or odd combinations may hint at generated code.")
    for i in order:
        parts = ", ".join(f"{f}={v:g} (typical {m:g})" for f, v, m in why[i])
        print(f"row {i}: anomaly score={s[i]:.3f}; most unusual: {parts}")
    print("RESULT " + json.dumps({"strange": [int(i) for i in order]}))


if __name__ == "__main__":
    main()
