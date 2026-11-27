import json
import sys

import numpy as np

from ask2 import build


def strangest(path, k=5):
    from sklearn.ensemble import IsolationForest
    header, goal_idx, X, G = build(path)
    feat = [h for i, h in enumerate(header)
            if i not in goal_idx and h[:1].isupper() and not h.endswith("X")]
    n = len(X)
    if n == 0:
        return [], [], feat, X
    T = np.sign(X) * np.log1p(np.abs(X))
    keep = T.std(axis=0) > 0
    Tk = T[:, keep] if keep.any() else T
    iso = IsolationForest(n_estimators=300, random_state=0, n_jobs=-1)
    iso.fit(Tk)
    s = -iso.score_samples(Tk)  # higher = stranger
    order = [int(i) for i in np.argsort(-s, kind="stable")][:min(k, n)]
    return order, s, feat, T


def reasons(T, feat, row, m=3):
    med = np.median(T, axis=0)
    mad = np.median(np.abs(T - med), axis=0) * 1.4826
    sd = T.std(axis=0)
    scale = np.where(mad > 0, mad, np.where(sd > 0, sd, 1.0))
    z = (T[row] - med) / scale
    idx = np.argsort(-np.abs(z))[:m]
    return [(feat[j], float(z[j])) for j in idx]


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    order, s, feat, T = strangest(sys.argv[1])
    print("Methods that look least like the rest of the codebase "
          "(outliers by isolation forest on the metrics; possible generated code), strangest first:")
    for r in order:
        rs = ", ".join(f"{f} (robust z={z:+.1f})" for f, z in reasons(T, feat, r))
        print(f"row {r}: anomaly score {s[r]:.3f}; most unusual: {rs}")
    print("RESULT " + json.dumps({"strange": order}))


if __name__ == "__main__":
    main()
