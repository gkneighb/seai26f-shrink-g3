import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, find_goal
from ask2 import goal_indices, feature_indices, build_features, to_float

BUDGET = 12
N_INIT = 5


def spread_start(Z, k):
    """Farthest-point selection, starting nearest the centroid."""
    n = len(Z)
    first = int(np.argmin(((Z - Z.mean(axis=0)) ** 2).sum(axis=1)))
    chosen = [first]
    d = ((Z - Z[first]) ** 2).sum(axis=1)
    while len(chosen) < min(k, n):
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, ((Z - Z[nxt]) ** 2).sum(axis=1))
    return chosen


def fit(X, idx, ys):
    m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    m.fit(X[idx], np.array(ys))
    return m


def select(path):
    header, rows = load(path)
    gi = find_goal(header)
    goals = goal_indices(header)
    fidx = feature_indices(header, goals)
    X = build_features(rows, fidx)
    n = len(rows)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd

    known = {}
    labelled = []

    def look(i):
        labelled.append(i)
        v = to_float(rows[i][gi]) if gi < len(rows[i]) else None
        if v is not None:
            known[i] = v

    for i in spread_start(Z, min(N_INIT, BUDGET, n)):
        look(i)

    while len(labelled) < min(BUDGET, n):
        if len(known) < 2:
            rest = [i for i in range(n) if i not in labelled]
            look(rest[0])
            continue
        idx = list(known.keys())
        m = fit(X, idx, [known[i] for i in idx])
        cand = [i for i in range(n) if i not in labelled]
        tp = np.array([t.predict(X[cand]) for t in m.estimators_])
        lcb = tp.mean(axis=0) - tp.std(axis=0)
        look(cand[int(np.argmin(lcb))])

    idx = list(known.keys())
    if idx:
        m = fit(X, idx, [known[i] for i in idx])
        pred = m.predict(X)
    else:
        pred = np.zeros(n)
    score = np.array([known.get(i, pred[i]) for i in range(n)])
    order = sorted(range(n), key=lambda i: score[i])
    picks = order[:BUDGET]
    return header, gi, rows, labelled, known, score, picks


def main():
    header, gi, rows, labelled, known, score, picks = select(sys.argv[1])
    print(f"Looked at the bill of {len(labelled)} rows: {labelled}")
    print(f"Recommended {len(picks)} runs for {header[gi]} (lower is better), best first:")
    for i in picks:
        src = "recorded" if i in known else "predicted"
        print(f"  row {i}: {src} bill {score[i]:.4f}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
