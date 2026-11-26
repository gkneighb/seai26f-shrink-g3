import sys
import json

import numpy as np
from sklearn.ensemble import IsolationForest

from ask1 import load
from ask2 import feature_names, build_matrix


def strange_rows(header, rows, k=5):
    feats = feature_names(header)
    X = build_matrix(header, rows, feats)
    n = len(rows)
    if n == 0 or not feats:
        return [], np.zeros(n)
    # log-transform to tame heavy tails, then standardize robustly
    Xl = np.sign(X) * np.log1p(np.abs(X))
    med = np.median(Xl, axis=0)
    q75, q25 = np.percentile(Xl, [75, 25], axis=0)
    scale = q75 - q25
    sd = Xl.std(0)
    scale = np.where(scale > 0, scale, np.where(sd > 0, sd, 1.0))
    Z = (Xl - med) / scale
    Z = np.clip(Z, -20, 20)
    # combined score: isolation forest + robust distance
    iso = IsolationForest(n_estimators=300, random_state=0, n_jobs=-1)
    iso.fit(Z)
    s_iso = -iso.score_samples(Z)
    dist = np.sqrt((Z ** 2).mean(1))

    def rank(v):
        return np.argsort(np.argsort(v)) / max(1, n - 1)

    score = rank(s_iso) + rank(dist)
    order = sorted(range(n), key=lambda i: (-score[i], i))
    return order[:k], score


def main():
    path = sys.argv[1]
    header, rows = load(path)
    top, score = strange_rows(header, rows)
    feats = feature_names(header)
    X = build_matrix(header, rows, feats)
    print("Methods that look least like the rest of the codebase "
          "(outliers across all numeric metrics), strangest first:")
    for i in top:
        dev = np.abs((X[i] - np.median(X, 0)) / np.where(X.std(0) > 0, X.std(0), 1.0))
        cols = [feats[j] for j in np.argsort(-dev)[:3]]
        print(f"row {i}: strangeness {score[i]:.3f}; most unusual: {', '.join(cols)}")
    print("Unusual size/shape metrics can hint at generated code, "
          "but the data alone cannot confirm it.")
    print("RESULT " + json.dumps({"strange": [int(i) for i in top]}))


if __name__ == "__main__":
    main()
