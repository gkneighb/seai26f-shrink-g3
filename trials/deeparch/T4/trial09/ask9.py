import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from ask1 import load
from ask2 import to_float, build_features, GOAL


def find_strange(path, k=5):
    header, rows = load(path)
    gi = header.index(GOAL)
    X = build_features(header, rows, gi)
    y = np.array([to_float(r[gi]) if len(r) > gi else None
                  if False else (to_float(r[gi]) if len(r) > gi else None)
                  for r in rows], dtype=object)
    known = [i for i, v in enumerate(y) if v is not None]
    if len(known) < 5:
        return [], {}
    yk = np.array([float(y[i]) for i in known])
    # work on log scale if all positive (bills are skewed)
    uselog = bool(np.all(yk > 0))
    t = np.log(yk) if uselog else yk
    Xk = X[known]
    n = len(known)
    oof = np.zeros(n)
    nsplit = min(10, n)
    kf = KFold(n_splits=nsplit, shuffle=True, random_state=0)
    for tr, te in kf.split(Xk):
        m = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=2)
        m.fit(Xk[tr], t[tr])
        oof[te] = m.predict(Xk[te])
    res = t - oof
    med = np.median(res)
    mad = np.median(np.abs(res - med)) * 1.4826
    if mad == 0:
        mad = res.std() or 1.0
    score = np.abs(res - med) / mad
    order = np.argsort(-score, kind="stable")[:k]
    strange = [known[i] for i in order]
    info = {known[i]: (float(yk[i]), float(np.exp(oof[i]) if uselog else oof[i]),
                       float(score[i])) for i in order}
    return strange, info


def main():
    path = sys.argv[1]
    strange, info = find_strange(path)
    print("Runs whose bill fits their settings worst (out-of-fold model residual):")
    for i in strange:
        a, p, s = info[i]
        print(f"row {i}: actual bill = {a:.4f}, expected from settings = {p:.4f}, score = {s:.1f}")
    print("RESULT " + json.dumps({"strange": strange}))


if __name__ == "__main__":
    main()
