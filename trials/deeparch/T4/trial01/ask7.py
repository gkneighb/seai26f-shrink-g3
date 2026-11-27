import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import parse_float, GOAL
from ask4 import row_features

BUDGET = 12
INIT = 6


def farthest(Z, k):
    n = len(Z)
    center = Z.mean(axis=0)
    chosen = [int(np.argmin(((Z - center) ** 2).sum(axis=1)))]
    d = ((Z - Z[chosen[0]]) ** 2).sum(axis=1)
    while len(chosen) < min(k, n):
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, ((Z - Z[j]) ** 2).sum(axis=1))
    return chosen


def select(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    X = np.array([row_features(r, feat_idx) for r in rows], float)
    n = len(rows)
    sd = X.std(axis=0)
    sd[sd == 0] = 1
    Z = (X - X.mean(axis=0)) / sd

    labelled = []
    known = {}

    def look(i):
        labelled.append(i)
        r = rows[i]
        y = parse_float(r[gi]) if len(r) > gi else None
        if y is not None:
            known[i] = y

    for i in farthest(Z, INIT):
        look(i)

    while len(labelled) < min(BUDGET, n):
        rest = [i for i in range(n) if i not in labelled]
        if not rest:
            break
        if len(known) < 3:
            look(rest[0])
            continue
        idx = list(known)
        model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
        model.fit(X[idx], np.array([known[i] for i in idx]))
        per = np.array([t.predict(X[rest]) for t in model.estimators_])
        score = per.mean(axis=0) - 0.5 * per.std(axis=0)
        look(rest[int(np.argmin(score))])

    idx = list(known)
    scores = {}
    if idx:
        model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1)
        model.fit(X[idx], np.array([known[i] for i in idx]))
        pred = model.predict(X)
    else:
        pred = np.zeros(n)
    for i in range(n):
        scores[i] = known[i] if i in known else float(pred[i])
    picks = sorted(range(n), key=lambda i: scores[i])[:BUDGET]
    return picks, labelled, scores, known


def main():
    picks, labelled, scores, known = select(sys.argv[1])
    print(f"Looked at the bill of {len(labelled)} rows to learn; recommending {len(picks)} runs (cheapest expected first):")
    for i in picks:
        kind = "actual" if i in known else "predicted"
        print(f"  row {i}: {kind} bill {scores[i]:.4g}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
