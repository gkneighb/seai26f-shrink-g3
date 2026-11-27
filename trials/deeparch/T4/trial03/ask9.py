import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from ask1 import load, find_goal, parse
from ask2 import goal_indices, feature_indices, build_features


def analyse(path, k=5):
    header, rows = load(path)
    gi = find_goal(header)
    goals = goal_indices(header)
    fidx = feature_indices(header, goals)
    X = build_features(rows, fidx)
    known = parse(rows, gi)
    ids = np.array([i for i, _ in known])
    y = np.array([v for _, v in known])
    n = len(ids)
    if n < 4:
        return header, gi, [], {}
    oof = np.zeros(n)
    kf = KFold(n_splits=min(k, n), shuffle=True, random_state=0)
    for tr, te in kf.split(ids):
        m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
        m.fit(X[ids[tr]], y[tr])
        oof[te] = m.predict(X[ids[te]])
    resid = y - oof
    med = np.median(resid)
    mad = np.median(np.abs(resid - med))
    scale = 1.4826 * mad
    if scale <= 0:
        scale = resid.std() or 1.0
    z = (resid - med) / scale
    order = np.argsort(-np.abs(z), kind="mergesort")
    top = [int(ids[i]) for i in order[:5]]
    info = {int(ids[i]): (float(y[i]), float(oof[i]), float(z[i])) for i in order[:5]}
    return header, gi, top, info


def main():
    header, gi, top, info = analyse(sys.argv[1])
    print(f"Rows whose {header[gi]} does not fit their settings "
          f"(out-of-fold model prediction vs recorded bill):")
    for r in top:
        a, p, z = info[r]
        print(f"  row {r}: recorded {a:.4f}, expected {p:.4f}, robust z={z:.1f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
