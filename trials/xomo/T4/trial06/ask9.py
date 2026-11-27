import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from ask1 import to_num
from ask2 import build


def analyse(path):
    header, rows, goals, feats = build(path)
    ok = []
    for n, r in enumerate(rows):
        g = [to_num(r[i]) if i < len(r) else None for i in goals]
        if all(v is not None for v in g):
            ok.append((n, g))
    if len(ok) < 3:
        return header, goals, [], {}
    idx = [n for n, _ in ok]
    Y = np.array([g for _, g in ok], float)
    X = np.array([[np.nan if (i >= len(rows[n]) or to_num(rows[n][i]) is None)
                   else to_num(rows[n][i]) for i in feats] for n in idx], float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    X = np.where(np.isnan(X), med, X)
    Yt = np.where(Y > 0, np.log(np.where(Y > 0, Y, 1)), Y)
    nf = min(5, len(idx))
    kf = KFold(n_splits=nf, shuffle=True, random_state=1)
    Z = np.zeros_like(Yt)
    for k in range(Yt.shape[1]):
        pred = np.zeros(len(idx))
        for tr, te in kf.split(X):
            m = RandomForestRegressor(n_estimators=100, random_state=1, n_jobs=1)
            m.fit(X[tr], Yt[tr, k])
            pred[te] = m.predict(X[te])
        res = Yt[:, k] - pred
        mad = np.median(np.abs(res - np.median(res))) * 1.4826
        if mad <= 0:
            mad = res.std() if res.std() > 0 else 1.0
        Z[:, k] = (res - np.median(res)) / mad
    score = np.sqrt((Z ** 2).mean(axis=1))
    order = np.argsort(-score, kind="mergesort")
    ranked = [idx[i] for i in order]
    sc = {idx[i]: float(score[i]) for i in range(len(idx))}
    return header, goals, ranked, sc


def main():
    path = sys.argv[1]
    header, goals, ranked, sc = analyse(path)
    top = ranked[:5]
    print("Plans whose recorded effort, months, defects and risk look least consistent")
    print("with their inputs (random forest, cross-validated; larger score = stranger):")
    for n in top:
        print(f"  row {n}: strangeness {sc[n]:.2f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
