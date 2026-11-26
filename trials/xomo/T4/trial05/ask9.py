import sys, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from ask1 import load
from ask2 import tofloat, build_features


def strange(path):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    n = len(rows)
    X = build_features(header, rows)
    Z = np.zeros((n, len(goals)))
    for j, g in enumerate(goals):
        y = [tofloat(r[g]) if g < len(r) else None for r in rows]
        idx = np.array([k for k, v in enumerate(y) if v is not None])
        if len(idx) < 10:
            continue
        yy = np.array([y[k] for k in idx], dtype=float)
        oof = np.zeros(len(idx))
        kf = KFold(n_splits=min(5, len(idx)), shuffle=True, random_state=1)
        for tr, te in kf.split(idx):
            m = RandomForestRegressor(n_estimators=100, random_state=1, n_jobs=1)
            m.fit(X[idx[tr]], yy[tr])
            oof[te] = m.predict(X[idx[te]])
        res = yy - oof
        sd = res.std() or 1.0
        Z[idx, j] = np.abs(res) / sd
    score = np.sqrt((Z ** 2).sum(axis=1))
    order = sorted(range(n), key=lambda k: (-score[k], k))
    return header, goals, Z, score, order


def main():
    path = sys.argv[1]
    header, goals, Z, score, order = strange(path)
    top = order[:5]
    print("Strangest plans: goals that a model of the other plans (cross-validated) "
          "cannot explain from the plan's inputs:")
    for k in top:
        worst = int(np.argmax(Z[k]))
        print("row %d strangeness %.3f (largest misfit: %s, %.2f std devs)"
              % (k, score[k], header[goals[worst]], Z[k][worst]))
    print("RESULT " + json.dumps({"strange": [int(k) for k in top]}))


if __name__ == "__main__":
    main()
