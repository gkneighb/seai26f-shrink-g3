import sys
import json
import numpy as np

from ask1 import load, goal_indices, to_num
from ask2 import build, vec


def strange(header, data, k=5):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold

    gi, feat = build(header, data)
    n = len(data)
    X = np.array([[np.nan if v is None else v for v in vec(r, feat)] for r in data], float)
    if X.size == 0:
        return [], {}
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    Y = np.array([[np.nan if (i >= len(r) or to_num(r[i]) is None) else to_num(r[i])
                   for i in gi] for r in data], float)
    Z = np.zeros((n, len(gi)))
    for j in range(len(gi)):
        ok = np.where(~np.isnan(Y[:, j]))[0]
        if len(ok) < 10:
            continue
        y = Y[ok, j]
        sd = y.std()
        if sd == 0:
            continue
        res = np.zeros(len(ok))
        kf = KFold(n_splits=min(10, len(ok)), shuffle=True, random_state=0)
        for tr, te in kf.split(ok):
            m = RandomForestRegressor(n_estimators=100, random_state=0, min_samples_leaf=2)
            m.fit(X[ok[tr]], y[tr])
            res[te] = y[te] - m.predict(X[ok[te]])
        s = np.median(np.abs(res - np.median(res))) * 1.4826
        if s == 0:
            s = res.std() or 1.0
        Z[ok, j] = np.abs(res - np.median(res)) / s
    score = np.sqrt((Z ** 2).sum(axis=1))
    order = sorted(range(n), key=lambda i: -score[i])
    return order[:k], {i: Z[i] for i in order[:k]}


def main():
    header, data = load(sys.argv[1])
    gi = goal_indices(header)
    top, zs = strange(header, data)
    print("Plans whose goals least fit their settings "
          "(cross-validated random forest residuals, strangest first):")
    for i in top:
        parts = ", ".join("%s off by %.1f" % (header[g], z) for g, z in zip(gi, zs[i]))
        print("  row %d: %s" % (i, parts))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
