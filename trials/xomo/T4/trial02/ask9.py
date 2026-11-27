import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from ask1 import load, goal_indexes, to_float
from ask2 import feature_indexes, build_matrix


def strangeness(header, rows):
    gi = goal_indexes(header)
    fi = feature_indexes(header)
    X = build_matrix(rows, fi)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xf = np.where(np.isnan(X), med, X)
    Y = np.full((len(rows), len(gi)), np.nan)
    for n, r in enumerate(rows):
        for k, i in enumerate(gi):
            if i < len(r):
                v = to_float(r[i])
                if v is not None:
                    Y[n, k] = v
    ok = [n for n in range(len(rows)) if not np.any(np.isnan(Y[n]))]
    ok = np.array(ok, dtype=int)
    if len(ok) < 10:
        return gi, {}, {}
    Yo = Y[ok]
    Xo = Xf[ok]
    pred = np.zeros_like(Yo)
    kf = KFold(n_splits=min(10, len(ok)), shuffle=True, random_state=1)
    for tr, te in kf.split(Xo):
        m = RandomForestRegressor(n_estimators=100, random_state=1, n_jobs=1,
                                  min_samples_leaf=2)
        m.fit(Xo[tr], Yo[tr])
        pred[te] = m.predict(Xo[te])
    res = Yo - pred
    # robust scale
    mad = np.median(np.abs(res - np.median(res, axis=0)), axis=0) * 1.4826
    sd = np.where(mad > 0, mad, np.std(res, axis=0))
    sd = np.where(sd > 0, sd, 1.0)
    z = res / sd
    score = np.sqrt((z ** 2).mean(axis=1))
    scores = {int(n): float(s) for n, s in zip(ok, score)}
    detail = {int(n): z[j] for j, n in enumerate(ok)}
    return gi, scores, detail


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi, scores, detail = strangeness(header, rows)
    order = sorted(scores, key=lambda n: (-scores[n], n))
    top = order[:5]
    print("Plans whose goals least fit their inputs (out-of-fold random forest residuals,")
    print("robustly scaled per goal; higher = stranger):")
    for n in top:
        z = detail[n]
        parts = ", ".join(f"{header[i]} z={v:+.1f}" for i, v in zip(gi, z))
        print(f"row {n}: strangeness={scores[n]:.2f}  {parts}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
