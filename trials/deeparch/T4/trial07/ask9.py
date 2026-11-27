import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL


def residuals(header, rows):
    n = len(header)
    gi = header.index(GOAL)
    feat_idx = [i for i, h in enumerate(header)
                if i != gi and not h.endswith("X")]
    X, y, ids = [], [], []
    for k, r in enumerate(rows):
        if len(r) < n:
            r = list(r) + ["?"] * (n - len(r))
        v = to_float(r[gi])
        if v is None:
            continue
        X.append([to_float(r[i]) for i in feat_idx])
        y.append(v)
        ids.append(k)
    if not y:
        return [], np.array([])
    medians = []
    for j in range(len(feat_idx)):
        col = [x[j] for x in X if x[j] is not None]
        medians.append(float(np.median(col)) if col else 0.0)
    Xa = np.array([[medians[j] if v is None else v for j, v in enumerate(x)]
                   for x in X], dtype=float)
    ya = np.array(y, dtype=float)
    if len(ya) < 10:
        res = ya - np.median(ya)
    else:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import KFold
        res = np.zeros(len(ya))
        k = min(5, len(ya))
        for tr, te in KFold(k, shuffle=True, random_state=0).split(Xa):
            m = RandomForestRegressor(n_estimators=200, random_state=0,
                                      n_jobs=1)
            m.fit(Xa[tr], ya[tr])
            res[te] = ya[te] - m.predict(Xa[te])
    return ids, res


def main():
    path = sys.argv[1]
    header, rows = load(path)
    ids, res = residuals(header, rows)
    if len(ids) == 0:
        print("No runs with a bill.")
        print("RESULT " + json.dumps({"strange": []}))
        return
    med = np.median(res)
    mad = np.median(np.abs(res - med))
    scale = 1.4826 * mad if mad > 0 else (res.std() or 1.0)
    score = np.abs(res - med) / scale
    order = np.argsort(-score)[:5]
    strange = [int(ids[i]) for i in order]
    print("Runs whose bill fits their settings worst "
          "(out-of-fold model residual):")
    for i in order:
        print(f"row {ids[i]}: residual {res[i]:.4f} "
              f"(robust z = {score[i]:.1f})")
    print("RESULT " + json.dumps({"strange": strange}))


if __name__ == "__main__":
    main()
