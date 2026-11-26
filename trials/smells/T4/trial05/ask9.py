import sys
import json

import numpy as np
from sklearn.ensemble import IsolationForest

from ask1 import load
from ask2 import build, impute


def strange(header, rows, k=5):
    goals, feats, X, Y = build(header, rows)
    n = len(rows)
    if n == 0 or not feats:
        return [], None, feats
    Xi = impute(X, X)
    Z = np.sign(Xi) * np.log1p(np.abs(Xi))
    keep = Z.std(axis=0) > 0
    if keep.sum() == 0:
        return list(range(min(k, n))), Z, feats
    Z = Z[:, keep]
    kf = [f for f, m in zip(feats, keep) if m]
    med = np.median(Z, axis=0)
    mad = np.median(np.abs(Z - med), axis=0)
    sd = np.where(mad > 0, mad * 1.4826, Z.std(axis=0))
    sd = np.where(sd > 0, sd, 1.0)
    R = (Z - med) / sd
    iso = IsolationForest(n_estimators=300, random_state=0, n_jobs=-1)
    iso.fit(Z)
    s = -iso.score_samples(Z)
    order = sorted(range(n), key=lambda i: (-s[i], i))
    return order[:k], (R, kf, s), feats


def main():
    path = sys.argv[1]
    header, rows = load(path)
    top, info, feats = strange(header, rows)
    print("Methods least like the rest of the codebase (outlier score from metrics only; "
          "goal columns not used), strangest first:")
    if info is not None:
        R, kf, s = info
        for i in top:
            dev = np.argsort(-np.abs(R[i]))[:3]
            parts = ["%s (%.1f robust SDs)" % (kf[j], R[i][j]) for j in dev]
            print("row %d: anomaly score %.3f; most unusual: %s" % (i, s[i], ", ".join(parts)))
    print("Extreme size, complexity or odd attribute/method mixes can hint at generated code, "
          "but review these rows to confirm.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
