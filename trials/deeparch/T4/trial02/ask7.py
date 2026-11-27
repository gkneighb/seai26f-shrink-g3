import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import to_float, GOAL, is_ignored

BUDGET = 12
N_INIT = 5


def features(header, rows):
    goal = header.index(GOAL)
    feat = [j for j, h in enumerate(header) if j != goal and not is_ignored(h)]
    X = np.full((len(rows), len(feat)), np.nan)
    for i, r in enumerate(rows):
        for k, j in enumerate(feat):
            if j < len(r):
                v = to_float(r[j])
                if v is not None:
                    X[i, k] = v
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0) if len(rows) else np.zeros(len(feat))
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    return Z


def look(header, rows, i):
    """Spend one look at a row's goal."""
    goal = header.index(GOAL)
    return to_float(rows[i][goal]) if len(rows[i]) > goal else None


def fit(Z, labelled, ys):
    m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    m.fit(Z[labelled], np.array(ys))
    return m


def predict(m, Z, idxs):
    allp = np.array([t.predict(Z[idxs]) for t in m.estimators_])
    return allp.mean(axis=0), allp.std(axis=0)


def select(header, rows):
    n = len(rows)
    Z = features(header, rows)
    labelled = []
    known = {}
    if n == 0:
        return labelled, [], known
    # initial diverse set: farthest-point from the most central row
    c = int(np.argmin(((Z - Z.mean(axis=0)) ** 2).sum(axis=1)))
    chosen = [c]
    d = ((Z - Z[c]) ** 2).sum(axis=1)
    while len(chosen) < min(N_INIT, n):
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, ((Z - Z[nxt]) ** 2).sum(axis=1))
    for i in chosen:
        labelled.append(i)
        v = look(header, rows, i)
        if v is not None:
            known[i] = v
    # adaptive rounds
    while len(labelled) < min(BUDGET, n):
        rest = [i for i in range(n) if i not in labelled]
        if len(known) >= 3:
            tr = list(known.keys())
            m = fit(Z, tr, [known[k] for k in tr])
            mu, sd = predict(m, Z, rest)
            score = mu - 1.0 * sd
            i = rest[int(np.argmin(score))]
        else:
            i = rest[0]
        labelled.append(i)
        v = look(header, rows, i)
        if v is not None:
            known[i] = v
    # final ranking
    scores = {}
    rest = [i for i in range(n) if i not in known]
    if len(known) >= 3:
        tr = list(known.keys())
        m = fit(Z, tr, [known[k] for k in tr])
        if rest:
            mu, _ = predict(m, Z, rest)
            for i, p in zip(rest, mu):
                scores[i] = float(p)
    else:
        for i in rest:
            scores[i] = float("inf")
    for i, v in known.items():
        scores[i] = v
    picks = sorted(scores, key=lambda i: scores[i])[:BUDGET]
    return labelled, picks, scores, known


def main():
    header, rows = load(sys.argv[1])
    labelled, picks, scores, known = select(header, rows)
    print("Twelve runs to launch (best first); rows with a recorded bill were looked at, others are model estimates:")
    for i in picks:
        tag = "recorded" if i in known else "estimated"
        print("row %d: %s bill %.4f" % (i, tag, scores[i]))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
