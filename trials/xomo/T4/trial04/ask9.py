import sys
import json

import numpy as np

from ask1 import load, to_num, goal_columns
from ask2 import feature_columns, build_features


def strange(header, data, top=5):
    from sklearn.ensemble import RandomForestRegressor
    goals = goal_columns(header)
    n = len(data)
    X = build_features(header, data, feature_columns(header))
    total = np.zeros(n)
    worst = {}
    for i, _ in goals:
        vals = [to_num(r[i]) if i < len(r) else None for r in data]
        idx = [k for k, v in enumerate(vals) if v is not None]
        if len(idx) < 8:
            continue
        y = np.array([vals[k] for k in idx], dtype=float)
        if y.min() > 0:
            y = np.log(y)
        m = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1,
                                  oob_score=True, min_samples_leaf=2)
        m.fit(X[idx], y)
        pred = np.nan_to_num(m.oob_prediction_, nan=float(np.mean(y)))
        res = y - pred
        med = np.median(res)
        mad = np.median(np.abs(res - med)) * 1.4826
        if mad <= 0:
            mad = res.std() or 1.0
        z = (res - med) / mad
        for k, zz in zip(idx, z):
            total[k] += zz * zz
            worst.setdefault(k, []).append((abs(zz), header[i]))
    order = sorted(range(n), key=lambda r: (-total[r], r))[:top]
    return order, total, worst


def main():
    header, data = load(sys.argv[1])
    order, total, worst = strange(header, data)
    print("Plans whose goals least fit what their settings predict "
          "(out-of-bag random forest residuals, strangest first):")
    for r in order:
        w = max(worst.get(r, [(0, "-")]))
        print(f"row {r}: oddness={total[r]:.2f}; most off on {w[1]}")
    print("RESULT " + json.dumps({"strange": [int(r) for r in order]}))


if __name__ == "__main__":
    main()
