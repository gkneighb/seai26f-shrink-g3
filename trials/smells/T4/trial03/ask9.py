import sys
import json

from ask1 import load, to_float
from ask7 import feature_cols


def strange(path, k=5):
    import numpy as np
    from sklearn.ensemble import IsolationForest

    header, rows = load(path)
    goals, numeric = feature_cols(header)
    X = np.array([[to_float(r[c]) if c < len(r) else float("nan") for c in numeric]
                  for r in rows], dtype=float)
    X = np.nan_to_num(X, nan=0.0)
    n = len(rows)
    if n == 0:
        return [], np.array([]), header, numeric, X

    # robust scaling
    med = np.median(X, axis=0)
    q1 = np.quantile(X, 0.25, axis=0)
    q3 = np.quantile(X, 0.75, axis=0)
    scale = q3 - q1
    sd = X.std(axis=0)
    scale = np.where(scale == 0, sd, scale)
    scale[scale == 0] = 1.0
    Z = (X - med) / scale
    Z = np.clip(Z, -50, 50)

    iso = IsolationForest(n_estimators=300, random_state=0, n_jobs=-1)
    iso.fit(Z)
    s = -iso.score_samples(Z)
    order = sorted(range(n), key=lambda i: (-s[i], i))
    return order[:k], s, header, numeric, X


def main():
    path = sys.argv[1]
    top, s, header, numeric, X = strange(path)
    print("Methods that look least like the rest of the codebase "
          "(isolation-forest anomaly score on the code metrics; rows numbered from 0):")
    import numpy as np
    med = np.median(X, axis=0) if len(X) else None
    sd = X.std(axis=0) if len(X) else None
    for i in top:
        devs = []
        for j, c in enumerate(numeric):
            d = sd[j] if sd[j] > 0 else 1.0
            devs.append((abs(X[i, j] - med[j]) / d, header[c], X[i, j]))
        devs.sort(key=lambda t: -t[0])
        desc = ", ".join(f"{n}={v:g}" for _, n, v in devs[:3])
        print(f"  row {i}: score {s[i]:.3f}; most unusual: {desc}")
    print("These are outliers in size, complexity and structure; unusually large, "
          "regular or extreme methods are plausible candidates for generated code, "
          "but this should be confirmed by inspecting them.")
    print("RESULT " + json.dumps({"strange": [int(i) for i in top]}))


if __name__ == "__main__":
    main()
