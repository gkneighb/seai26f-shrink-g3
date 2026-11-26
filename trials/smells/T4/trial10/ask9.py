import sys
import json

import numpy as np
from sklearn.ensemble import IsolationForest

from ask1 import load
from ask2 import build


def strange(path, k=5):
    header, rows = load(path)
    X, _, _ = build(header, rows)
    X = np.where(np.isfinite(X), X, np.nan)
    if X.shape[1] == 0:
        return [], np.zeros(len(rows))
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(med, inds[1])
    Z = np.log1p(np.clip(X, 0, None))
    sd = Z.std(axis=0)
    keep = sd > 0
    Z = Z[:, keep]
    if Z.shape[1] == 0 or len(Z) < 2:
        return list(range(min(k, len(rows)))), np.zeros(len(rows))
    clf = IsolationForest(n_estimators=300, random_state=0, n_jobs=1)
    clf.fit(Z)
    s = -clf.score_samples(Z)
    order = sorted(range(len(s)), key=lambda i: (-s[i], i))
    return [int(i) for i in order[:k]], s


def main():
    top, s = strange(sys.argv[1])
    print("Methods that look least like the rest of the codebase (most anomalous first),")
    print("judged by an isolation forest over all method/type metrics; unusual size, "
          "shape or structure may hint at generated code:")
    for i in top:
        print(f"- row {i}: anomaly score {s[i]:.3f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
