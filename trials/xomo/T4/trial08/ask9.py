import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict

from ask1 import load, to_num
from ask2 import feature_matrix
from ask4 import goal_cols


def strange(path, subset=None):
    header, data = load(path)
    goals = goal_cols(header)
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X")]
    X = feature_matrix(header, data, feats)
    rows, Y = [], []
    for n, r in enumerate(data):
        vals = [to_num(r[i]) if i < len(r) else None for i in goals]
        if goals and all(v is not None for v in vals):
            rows.append(n)
            Y.append(vals)
    if len(rows) < 6:
        return header, goals, []
    Y = np.array(Y, float)
    Y = np.sign(Y) * np.log1p(np.abs(Y))
    sd = Y.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Y - Y.mean(axis=0)) / sd
    k = min(5, len(rows))
    model = RandomForestRegressor(n_estimators=200, random_state=1,
                                  min_samples_leaf=2, n_jobs=-1)
    pred = cross_val_predict(model, X[rows], Z,
                             cv=KFold(k, shuffle=True, random_state=1))
    res = Z - pred
    rsd = res.std(axis=0)
    rsd[rsd == 0] = 1.0
    score = np.sqrt(((res / rsd) ** 2).sum(axis=1))
    out = [(float(s), n) for s, n in zip(score, rows)
           if subset is None or n in subset]
    out.sort(key=lambda t: (-t[0], t[1]))
    return header, goals, out


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(a.strip(",[]")) for a in sys.argv[2:] if a.strip(",[]"))
        except ValueError:
            subset = None
    header, goals, out = strange(path, subset)
    top = out[:5]
    print("Plans whose goal numbers fit their inputs worst "
          "(cross-validated random forest residuals, all goals combined):")
    for s, n in top:
        print(f"row {n}: oddness={s:.3f}")
    print("RESULT " + json.dumps({"strange": [n for _, n in top]}))


if __name__ == "__main__":
    main()
