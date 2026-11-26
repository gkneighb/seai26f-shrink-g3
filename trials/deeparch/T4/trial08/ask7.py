import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import parse_float, build_features

GOAL = "Aws-theano-"
BUDGET = 12
N_INIT = 5


def select(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    X = build_features(header, rows, feat)
    n = len(rows)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd

    labelled = []
    vals = {}

    def look(i):
        labelled.append(i)
        v = parse_float(rows[i][gi]) if gi < len(rows[i]) else None
        vals[i] = v

    budget = min(BUDGET, n)
    # space-filling start: row closest to the centre, then farthest points
    first = int(np.argmin(((Z - Z.mean(axis=0)) ** 2).sum(axis=1)))
    look(first)
    mind = ((Z - Z[first]) ** 2).sum(axis=1)
    while len(labelled) < min(N_INIT, budget):
        mind[labelled] = -1
        nxt = int(np.argmax(mind))
        look(nxt)
        mind = np.minimum(mind, ((Z - Z[nxt]) ** 2).sum(axis=1))

    while len(labelled) < budget:
        known = [i for i in labelled if vals[i] is not None]
        rest = [i for i in range(n) if i not in vals]
        if not rest:
            break
        if len(known) >= 3:
            rf = RandomForestRegressor(n_estimators=200, random_state=0)
            rf.fit(Z[known], np.array([vals[i] for i in known]))
            per = np.array([t.predict(Z[rest]) for t in rf.estimators_])
            mu, s = per.mean(axis=0), per.std(axis=0)
            acq = mu - 0.5 * s
            look(rest[int(np.argmin(acq))])
        else:
            mind[labelled] = -1
            look(int(np.argmax(mind)))

    known = [i for i in labelled if vals[i] is not None]
    score = {}
    if len(known) >= 3:
        rf = RandomForestRegressor(n_estimators=300, random_state=0)
        rf.fit(Z[known], np.array([vals[i] for i in known]))
        pred = rf.predict(Z)
    else:
        pred = np.zeros(n)
    for i in range(n):
        if i in vals:
            score[i] = vals[i] if vals[i] is not None else float("inf")
        else:
            score[i] = float(pred[i])
    picks = sorted(range(n), key=lambda i: score[i])[:BUDGET]
    return labelled, picks, vals, score


def main():
    path = sys.argv[1]
    labelled, picks, vals, score = select(path)
    print("Looked at the bills of these rows (adaptive search):")
    for i in labelled:
        print(f"  row {i}: bill {vals[i]}")
    print("Recommended twelve runs, best first:")
    for i in picks:
        tag = "known" if i in vals else "predicted"
        print(f"  row {i}: {tag} bill {score[i]:.4f}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
