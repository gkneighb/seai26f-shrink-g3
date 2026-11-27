import sys
import json

from ask1 import load, build


def strange(path, top=5):
    import numpy as np
    from sklearn.ensemble import IsolationForest

    header, rows = load(path)
    X, goals, feats = build(header, rows)  # goal columns are not used
    n = len(rows)
    if n == 0 or not feats:
        return header, X, feats, np.zeros(n), []
    F = X[:, feats].copy()
    med = np.nanmedian(F, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(F))
    F[idx] = med[idx[1]]
    iso = IsolationForest(n_estimators=300, random_state=0, n_jobs=1)
    iso.fit(F)
    s = -iso.score_samples(F)  # higher = stranger
    order = sorted(range(n), key=lambda i: (-s[i], i))
    return header, F, feats, s, order[:top]


def main():
    path = sys.argv[1]
    header, F, feats, s, picks = strange(path)
    import numpy as np
    print("Methods that look least like the rest of the codebase "
          "(unsupervised outlier score; goal labels not used), strangest first:")
    if len(picks):
        med = np.median(F, axis=0)
        sd = F.std(axis=0)
        sd = np.where(sd == 0, 1, sd)
        for i in picks:
            z = np.abs(F[i] - med) / sd
            top = np.argsort(-z)[:3]
            why = ", ".join(f"{header[feats[k]]}={F[i, k]:g}" for k in top)
            print(f"  row {i}: anomaly score={s[i]:.3f}; most unusual: {why}")
        print("Unusually extreme metric profiles can indicate generated code, "
              "but this should be confirmed by inspecting the source.")
    print("RESULT " + json.dumps({"strange": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
