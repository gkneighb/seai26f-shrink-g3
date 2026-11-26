import sys
import json
import numpy as np
from sklearn.ensemble import IsolationForest

from ask1 import load
from ask2 import to_float


def feature_matrix(header, rows):
    feats = [i for i, h in enumerate(header)
             if h[:1].isupper() and not h.endswith("X")
             and not h.endswith("+") and not h.endswith("-")]
    X = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in feats]
                  for r in rows], dtype=float).reshape(len(rows), len(feats))
    if X.shape[0] == 0:
        return X, feats
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    return X, feats


def strangest(header, rows, k=5):
    X, feats = feature_matrix(header, rows)
    if len(X) == 0:
        return [], np.array([])
    # robust scaling
    med = np.median(X, axis=0)
    q1, q3 = np.quantile(X, 0.25, axis=0), np.quantile(X, 0.75, axis=0)
    scale = q3 - q1
    sd = X.std(axis=0)
    scale = np.where(scale < 1e-9, sd, scale)
    scale = np.where(scale < 1e-9, 1.0, scale)
    Z = (X - med) / scale
    Z = np.clip(Z, -50, 50)
    iso = IsolationForest(n_estimators=300, random_state=0, n_jobs=1)
    iso.fit(Z)
    s = -iso.score_samples(Z)
    # combine with robust distance rank for stability
    d = np.sqrt((Z ** 2).mean(axis=1))
    rs = s.argsort().argsort() / max(1, len(s) - 1)
    rd = d.argsort().argsort() / max(1, len(s) - 1)
    comb = rs + 0.5 * rd
    order = sorted(range(len(rows)), key=lambda n: (-comb[n], n))
    return order[:k], (Z, feats)


def main():
    header, rows = load(sys.argv[1])
    top, extra = strangest(header, rows)
    print("Methods that look least like the rest of the codebase (outlier detection on all metrics):")
    if top:
        Z, feats = extra
        for n in top:
            idx = np.argsort(-np.abs(Z[n]))[:3]
            parts = [f"{header[feats[j]]}={rows[n][feats[j]]}" for j in idx]
            print(f"row {n}: unusual in " + ", ".join(parts))
        print("Extreme size/complexity/coupling values with many unusual metrics at once "
              "can hint at generated code, but this is only a hint.")
    print("RESULT " + json.dumps({"strange": [int(n) for n in top]}))


if __name__ == "__main__":
    main()
