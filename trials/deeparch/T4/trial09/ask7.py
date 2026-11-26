import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import to_float, build_features, GOAL

N_LABEL = 10
N_PICK = 12


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi = header.index(GOAL)
    X = build_features(header, rows, gi)
    n = len(rows)
    if n == 0:
        print("No rows.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return

    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd

    labelled = []
    ys = {}

    def look(i):
        labelled.append(i)
        r = rows[i]
        v = to_float(r[gi]) if len(r) > gi else None
        if v is not None:
            ys[i] = v

    # diverse start: farthest-point sampling
    nlab = min(N_LABEL, n)
    n_init = min(6, nlab)
    first = int(np.argmin(((Z - np.median(Z, axis=0)) ** 2).sum(axis=1)))
    look(first)
    dmin = ((Z - Z[first]) ** 2).sum(axis=1)
    while len(labelled) < n_init:
        nxt = int(np.argmax(dmin))
        look(nxt)
        dmin = np.minimum(dmin, ((Z - Z[nxt]) ** 2).sum(axis=1))

    # exploit: label rows predicted cheapest
    while len(labelled) < nlab:
        cand = [i for i in range(n) if i not in labelled]
        if not cand:
            break
        if len(ys) >= 3:
            idx = list(ys)
            m = RandomForestRegressor(n_estimators=200, random_state=0)
            m.fit(X[idx], np.array([ys[i] for i in idx]))
            p = m.predict(X[cand])
            look(cand[int(np.argmin(p))])
        else:
            look(cand[int(np.argmax(dmin[cand]))])

    score = np.full(n, np.inf)
    if len(ys) >= 3:
        idx = list(ys)
        m = RandomForestRegressor(n_estimators=300, random_state=0)
        m.fit(X[idx], np.array([ys[i] for i in idx]))
        score = m.predict(X)
    elif ys:
        score[:] = np.mean(list(ys.values()))
    for i, v in ys.items():
        score[i] = v

    order = sorted(range(n), key=lambda i: (score[i], i))
    picks = order[:N_PICK]

    print("Recommended 12 runs (best first), with known or predicted bill:")
    for i in picks:
        tag = "actual" if i in ys else "predicted"
        print(f"row {i}: {tag} bill = {score[i]:.4f}")
    print(f"Looked at the bills of {len(labelled)} rows: {labelled}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
