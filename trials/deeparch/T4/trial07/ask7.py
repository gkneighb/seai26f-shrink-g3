import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL

BUDGET = 12


def features(header, rows):
    gi = header.index(GOAL)
    feat_idx = [i for i, h in enumerate(header)
                if i != gi and not h.endswith("X")]
    n = len(header)
    X = []
    for r in rows:
        if len(r) < n:
            r = list(r) + ["?"] * (n - len(r))
        X.append([to_float(r[i]) for i in feat_idx])
    X = np.array([[np.nan if v is None else v for v in x] for x in X],
                 dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j]
        ok = ~np.isnan(col)
        med = float(np.median(col[ok])) if ok.any() else 0.0
        col[~ok] = med
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    return gi, Z


def look(rows, gi, i):
    r = rows[i]
    if len(r) <= gi:
        return None
    return to_float(r[gi])


def fit_predict(Z, idx, ys):
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1,
                              min_samples_leaf=1)
    m.fit(Z[idx], np.array(ys))
    per = np.array([t.predict(Z) for t in m.estimators_])
    return per.mean(axis=0), per.std(axis=0)


def select(header, rows):
    gi, Z = features(header, rows)
    N = len(rows)
    labelled = []
    known = {}

    def do_label(i):
        labelled.append(i)
        v = look(rows, gi, i)
        if v is not None:
            known[i] = v

    # initial diverse design: farthest-point starting near the centre
    n_init = min(5, N, BUDGET)
    if N == 0:
        return [], [], {}
    start = int(np.argmin(((Z - Z.mean(axis=0)) ** 2).sum(axis=1)))
    do_label(start)
    d = ((Z - Z[start]) ** 2).sum(axis=1)
    while len(labelled) < n_init:
        i = int(np.argmax(d))
        do_label(i)
        d = np.minimum(d, ((Z - Z[i]) ** 2).sum(axis=1))

    # sequential model-guided labelling
    while len(labelled) < min(BUDGET, N):
        rest = [i for i in range(N) if i not in labelled]
        if len(known) >= 3:
            idx = list(known.keys())
            mu, sd = fit_predict(Z, idx, [known[i] for i in idx])
            score = mu - 0.5 * sd
            i = min(rest, key=lambda k: score[k])
        else:
            dd = np.min([((Z - Z[l]) ** 2).sum(axis=1) for l in labelled],
                        axis=0)
            i = max(rest, key=lambda k: dd[k])
        do_label(i)

    # final ranking
    est = {}
    if len(known) >= 3:
        idx = list(known.keys())
        mu, _ = fit_predict(Z, idx, [known[i] for i in idx])
        for i in range(N):
            est[i] = float(mu[i])
    else:
        for i in range(N):
            est[i] = float(np.mean(list(known.values()))) if known else 0.0
    for i, v in known.items():
        est[i] = v
    order = sorted(range(N), key=lambda k: est[k])
    picks = order[:min(12, N)]
    return labelled, picks, est, known


def main():
    path = sys.argv[1]
    header, rows = load(path)
    labelled, picks, est, known = select(header, rows)
    print(f"Looked at the bill of {len(labelled)} rows; "
          f"ranked the rest with a model.")
    print("Recommended twelve runs (cheapest expected first):")
    for i in picks:
        tag = "actual" if i in known else "estimated"
        print(f"row {i}: {tag} bill {est[i]:.4f}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
