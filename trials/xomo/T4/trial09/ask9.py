import sys
import json
import numpy as np
from ask1 import load
from ask2 import build_features, to_float


def run(path):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold
    header, rows = load(path)
    n = len(rows)
    rows = [list(r) + ["?"] * (len(header) - len(r)) for r in rows]
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    gset = set(goals)
    feat_idx = [i for i, h in enumerate(header)
                if i not in gset and not h.endswith("X")]
    X = build_features(header, rows, feat_idx)

    total = np.zeros(n)
    cnt = np.zeros(n)
    for gi in goals:
        v = [to_float(r[gi]) for r in rows]
        known = np.array([k for k in range(n) if v[k] is not None])
        if len(known) < 10:
            continue
        y = np.array([v[k] for k in known], dtype=float)
        # work in log space for skewed positive goals
        if (y > 0).all():
            y = np.log(y)
        pred = np.zeros(len(known))
        kf = KFold(n_splits=min(10, len(known)), shuffle=True, random_state=1)
        for tr, te in kf.split(known):
            m = RandomForestRegressor(n_estimators=100, random_state=1, n_jobs=-1)
            m.fit(X[known[tr]], y[tr])
            pred[te] = m.predict(X[known[te]])
        res = y - pred
        sd = res.std() or 1.0
        z = (res / sd) ** 2
        for k, s in zip(known, z):
            total[k] += s
            cnt[k] += 1
    score = np.where(cnt > 0, total / np.maximum(cnt, 1), 0.0)
    order = sorted(range(n), key=lambda k: -score[k])
    top = order[:5]
    print("Plans whose goals least fit their inputs (out-of-fold model residuals, "
          "higher = stranger):")
    for k in top:
        desc = ", ".join(f"{header[i]}={rows[k][i]}" for i in goals)
        print(f"  row {k}: strangeness {score[k]:.2f}  {desc}")
    print("RESULT " + json.dumps({"strange": [int(k) for k in top]}))


if __name__ == "__main__":
    run(sys.argv[1])
