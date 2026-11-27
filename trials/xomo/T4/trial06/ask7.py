import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import to_num
from ask2 import build
from ask4 import score_all

BUDGET = 12
INIT = 5


def features(rows, feats):
    X = np.array([[np.nan if (i >= len(r) or to_num(r[i]) is None) else to_num(r[i])
                   for i in feats] for r in rows], float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    return np.where(np.isnan(X), med, X)


def look(rows, goals, n):
    g = [to_num(rows[n][i]) if i < len(rows[n]) else None for i in goals]
    return g if all(v is not None for v in g) else None


def select(path):
    header, rows, goals, feats = build(path)
    signs = [1 if header[i].endswith("+") else -1 for i in goals]
    N = len(rows)
    if N == 0:
        return header, [], {}, []
    X = features(rows, feats)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - X.mean(axis=0)) / sd
    budget = min(BUDGET, N)

    labelled = []
    seen = {}
    # farthest-first start from the row nearest the centre
    first = int(np.argmin((Z ** 2).sum(axis=1)))
    labelled.append(first)
    d = ((Z - Z[first]) ** 2).sum(axis=1)
    while len(labelled) < min(INIT, budget):
        nxt = int(np.argmax(d))
        labelled.append(nxt)
        d = np.minimum(d, ((Z - Z[nxt]) ** 2).sum(axis=1))
    for n in labelled:
        seen[n] = look(rows, goals, n)

    while len(labelled) < budget:
        good = [n for n in labelled if seen[n] is not None]
        rest = [n for n in range(N) if n not in seen]
        if not rest:
            break
        if len(good) >= 3:
            y = score_all(np.array([seen[n] for n in good], float), signs)
            m = RandomForestRegressor(n_estimators=150, random_state=1, n_jobs=1)
            m.fit(X[good], y)
            per = np.array([t.predict(X[rest]) for t in m.estimators_])
            acq = per.mean(axis=0) - 0.5 * per.std(axis=0)
            nxt = rest[int(np.argmin(acq))]
        else:
            dd = np.min([((Z[rest] - Z[n]) ** 2).sum(axis=1) for n in labelled], axis=0)
            nxt = rest[int(np.argmax(dd))]
        labelled.append(nxt)
        seen[nxt] = look(rows, goals, nxt)

    good = [n for n in labelled if seen[n] is not None]
    scores = {}
    if good:
        sc = score_all(np.array([seen[n] for n in good], float), signs)
        scores = {n: float(sc[i]) for i, n in enumerate(good)}
    picks = sorted(good, key=lambda n: scores[n]) + [n for n in labelled if seen[n] is None]
    return header, labelled, scores, picks


def main():
    path = sys.argv[1]
    header, labelled, scores, picks = select(path)
    print("Twelve plans to send for full cost review (best first).")
    print("Chosen by looking at the outcomes of only these rows, steering each next look")
    print("with a random forest trained on inputs and the outcomes seen so far.")
    for n in picks:
        if n in scores:
            print(f"  row {n}: combined score {scores[n]:.3f} (0 = best)")
        else:
            print(f"  row {n}: outcomes not recorded")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
