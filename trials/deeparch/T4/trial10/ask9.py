import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import build_features, to_float, GOAL


def find_strange(header, rows, k=5, folds=5):
    g = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header)
                if j != g and not h.endswith("X")]
    X = build_features(header, rows, feat_idx)
    y = [to_float(r[g]) if len(r) > g else None for r in rows]
    known = np.array([i for i, v in enumerate(y) if v is not None])
    if len(known) == 0:
        return [], {}
    yk = np.array([y[i] for i in known])
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(known))
    parts = np.array_split(perm, min(folds, max(2, len(known))))
    resid = np.zeros(len(known))
    for p in parts:
        test = np.zeros(len(known), bool)
        test[p] = True
        tr = ~test
        if tr.sum() < 2:
            continue
        m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1,
                                  min_samples_leaf=2)
        m.fit(X[known[tr]], yk[tr])
        resid[test] = yk[test] - m.predict(X[known[test]])
    med = np.median(resid)
    mad = np.median(np.abs(resid - med))
    scale = 1.4826 * mad if mad > 0 else (resid.std() or 1.0)
    score = np.abs(resid - med) / scale
    order = np.argsort(-score)
    top = [int(known[i]) for i in order[:k]]
    info = {int(known[i]): (float(yk[i]), float(yk[i] - resid[i]), float(score[i]))
            for i in order[:k]}
    return top, info


def main():
    header, rows = load(sys.argv[1])
    top, info = find_strange(header, rows)
    print("Runs whose bill doesn't fit their settings "
          "(largest out-of-fold model residuals, strangest first):")
    for i in top:
        a, p, s = info[i]
        print(f"  row {i}: recorded bill {a:.4f}, expected from settings {p:.4f}, "
              f"robust score {s:.2f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
