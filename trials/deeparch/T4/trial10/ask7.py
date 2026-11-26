import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import build_features, to_float, GOAL

BUDGET = 12
N_INIT = 6


def farthest_points(Z, k):
    n = len(Z)
    center = Z.mean(axis=0)
    first = int(np.argmin(((Z - center) ** 2).sum(axis=1)))
    chosen = [first]
    d = ((Z - Z[first]) ** 2).sum(axis=1)
    while len(chosen) < min(k, n):
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, ((Z - Z[nxt]) ** 2).sum(axis=1))
    return chosen


def select(header, rows, budget=BUDGET):
    g = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header)
                if j != g and not h.endswith("X")]
    X = build_features(header, rows, feat_idx)
    n = len(rows)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd

    labels = {}  # row -> value or None (only these goals are ever read)

    def look(i):
        r = rows[i]
        labels[i] = to_float(r[g]) if len(r) > g else None

    for i in farthest_points(Z, min(N_INIT, budget, n)):
        look(i)

    while len(labels) < min(budget, n):
        known = [i for i, v in labels.items() if v is not None]
        rest = [i for i in range(n) if i not in labels]
        if not rest:
            break
        if len(known) < 2:
            nxt = rest[0]
        else:
            model = RandomForestRegressor(n_estimators=200, random_state=0,
                                          n_jobs=-1)
            model.fit(X[known], np.array([labels[i] for i in known]))
            per = np.array([t.predict(X[rest]) for t in model.estimators_])
            score = per.mean(axis=0) - 0.5 * per.std(axis=0)
            nxt = rest[int(np.argmin(score))]
        look(nxt)

    known = [i for i, v in labels.items() if v is not None]
    est = {}
    rest = [i for i in range(n) if i not in labels]
    if known and rest:
        model = RandomForestRegressor(n_estimators=300, random_state=0,
                                      n_jobs=-1)
        model.fit(X[known], np.array([labels[i] for i in known]))
        pred = model.predict(X[rest])
        est = {i: float(p) for i, p in zip(rest, pred)}
    for i in known:
        est[i] = labels[i]
    picks = sorted(est, key=lambda i: est[i])[:budget]
    return list(labels.keys()), picks, est, labels


def main():
    header, rows = load(sys.argv[1])
    labelled, picks, est, labels = select(header, rows)
    print("Looked up the bill for these rows (to learn the landscape):",
          labelled)
    print("Recommended twelve runs, cheapest expected first:")
    for i in picks:
        tag = "recorded" if i in labels else "estimated"
        print(f"  row {i}: {tag} bill {est[i]:.4f}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
