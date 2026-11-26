import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from ask1 import load
from ask2 import parse_float, GOAL
from ask4 import row_features


def analyse(path, k=5):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    X = np.array([row_features(r, feat_idx) for r in rows], float)
    ys = [parse_float(r[gi]) if len(r) > gi else None for r in rows]
    known = np.array([i for i, y in enumerate(ys) if y is not None])
    y = np.array([ys[i] for i in known])
    resid = np.zeros(len(known))
    if len(known) < 10:
        return [], {}
    kf = KFold(n_splits=min(10, len(known)), shuffle=True, random_state=0)
    for tr, te in kf.split(known):
        m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
        m.fit(X[known[tr]], y[tr])
        resid[te] = y[te] - m.predict(X[known[te]])
    med = np.median(resid)
    mad = np.median(np.abs(resid - med)) * 1.4826
    if mad == 0:
        mad = resid.std() or 1.0
    z = (resid - med) / mad
    order = np.argsort(-np.abs(z))
    top = [int(known[i]) for i in order[:5]]
    info = {int(known[i]): (float(y[i]), float(y[i] - resid[i]), float(z[i])) for i in order[:5]}
    return top, info


def main():
    top, info = analyse(sys.argv[1])
    print("Rows whose bill least fits their settings (cross-validated forest residuals):")
    for i in top:
        a, p, z = info[i]
        print(f"  row {i}: actual bill {a:.4g}, expected {p:.4g}, robust z {z:.1f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
