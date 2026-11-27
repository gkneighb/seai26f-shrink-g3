import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL, build

BUDGET = 12
N_INIT = 6


def features(header, rows):
    gi, feat_idx = build(header, rows)
    X = np.array([[np.nan if (k >= len(r) or to_float(r[k]) is None) else to_float(r[k])
                   for k in feat_idx] for r in rows], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    return gi, X, Z


def goal_of(rows, i, gi):
    return to_float(rows[i][gi]) if gi < len(rows[i]) else None


def choose(path):
    header, rows = load(path)
    n = len(rows)
    gi, X, Z = features(header, rows)
    if n == 0:
        return [], [], {}
    labelled, known = [], {}

    def look(i):
        labelled.append(i)
        v = goal_of(rows, i, gi)
        if v is not None:
            known[i] = v

    # space-filling initial design
    first = int(np.argmin(((Z - np.median(Z, axis=0)) ** 2).sum(axis=1)))
    chosen = [first]
    d = ((Z - Z[first]) ** 2).sum(axis=1)
    while len(chosen) < min(N_INIT, n):
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, ((Z - Z[j]) ** 2).sum(axis=1))
    for i in chosen:
        look(i)

    from sklearn.ensemble import RandomForestRegressor

    def fit():
        idx = list(known)
        if len(idx) < 3:
            return None
        m = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=1)
        m.fit(Z[idx], np.array([known[i] for i in idx]))
        return m

    while len(labelled) < min(BUDGET, n):
        m = fit()
        rest = [i for i in range(n) if i not in set(labelled)]
        if not rest:
            break
        if m is None:
            dd = [min(((Z[i] - Z[j]) ** 2).sum() for j in labelled) for i in rest]
            look(rest[int(np.argmax(dd))])
            continue
        per = np.array([t.predict(Z[rest]) for t in m.estimators_])
        score = per.mean(axis=0) - 0.5 * per.std(axis=0)
        look(rest[int(np.argmin(score))])

    m = fit()
    est = {}
    for i in range(n):
        if i in known:
            est[i] = known[i]
        elif m is not None:
            est[i] = float(m.predict(Z[i].reshape(1, -1))[0])
        else:
            est[i] = float("inf")
    # labelled rows with missing bill are not worth picking
    cand = [i for i in range(n) if not (i in labelled and i not in known)]
    cand.sort(key=lambda i: est[i])
    picks = cand[:BUDGET]
    return labelled, picks, est, known, header, rows


def main():
    path = sys.argv[1]
    out = choose(path)
    if len(out) == 3:
        print("No rows.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return
    labelled, picks, est, known, header, rows = out
    print(f"Looked at the bill of {len(labelled)} rows (budget 12): {labelled}")
    print("Recommended twelve runs, best (cheapest expected) first:")
    for i in picks:
        src = "measured" if i in known else "predicted"
        print(f"row {i}: {src} bill {est[i]:.4g}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
