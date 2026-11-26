import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from ask1 import load
from ask2 import parse_float, build_features

GOAL = "Aws-theano-"


def strange_rows(path, k=5):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    X = build_features(header, rows, feat)
    known, y = [], []
    for i, r in enumerate(rows):
        v = parse_float(r[gi]) if gi < len(r) else None
        if v is not None:
            known.append(i)
            y.append(v)
    known = np.array(known)
    y = np.array(y)
    n = len(known)
    if n < 4:
        return [], {}
    Xk = X[known]
    pred = np.zeros(n)
    nf = min(10, n)
    kf = KFold(n_splits=nf, shuffle=True, random_state=0)
    for tr, te in kf.split(Xk):
        m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
        m.fit(Xk[tr], y[tr])
        pred[te] = m.predict(Xk[te])
    resid = np.abs(y - pred)
    order = np.argsort(-resid, kind="stable")
    top = order[:k]
    picks = [int(known[t]) for t in top]
    info = {int(known[t]): (float(y[t]), float(pred[t])) for t in top}
    return picks, info


def main():
    path = sys.argv[1]
    picks, info = strange_rows(path)
    print("Runs whose bill fits their settings worst "
          "(actual vs. out-of-fold model expectation):")
    for i in picks:
        a, p = info[i]
        print(f"row {i}: actual bill {a:.4f}, expected {p:.4f}")
    print("RESULT " + json.dumps({"strange": picks}))


if __name__ == "__main__":
    main()
