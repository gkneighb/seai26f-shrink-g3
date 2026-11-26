import sys
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, rank
from ask2 import feature_indexes, build_matrix

BUDGET = 12
INIT = 4


def prepare(header, rows):
    X = build_matrix(rows, feature_indexes(header))
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    return np.where(np.isnan(X), med, X)


def initial(X, k):
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    km = KMeans(n_clusters=k, n_init=5, random_state=1).fit(Z)
    chosen = []
    for c in range(k):
        d = ((Z - km.cluster_centers_[c]) ** 2).sum(axis=1)
        for n in np.argsort(d):
            if int(n) not in chosen:
                chosen.append(int(n))
                break
    return chosen


def select(header, rows):
    N = len(rows)
    X = prepare(header, rows)
    labelled = initial(X, min(INIT, N))
    while len(labelled) < min(BUDGET, N):
        _, scored = rank(header, rows, set(labelled))
        rest = [n for n in range(N) if n not in labelled]
        if len(scored) >= 3:
            idx = [s[1] for s in scored]
            y = np.array([s[0] for s in scored])
            model = RandomForestRegressor(n_estimators=200, random_state=1,
                                          n_jobs=1, min_samples_leaf=1)
            model.fit(X[idx], y)
            per = np.array([t.predict(X[rest]) for t in model.estimators_])
            lcb = per.mean(axis=0) - 0.5 * per.std(axis=0)
            nxt = rest[int(np.argmin(lcb))]
        else:
            nxt = rest[0]
        labelled.append(nxt)
    _, scored = rank(header, rows, set(labelled))
    ranked = [s[1] for s in scored]
    picks = ranked + [n for n in labelled if n not in ranked]
    return labelled, picks, scored


def main():
    path = sys.argv[1]
    header, rows = load(path)
    labelled, picks, scored = select(header, rows)
    print(f"Send these {len(picks)} plans for full cost review (best first):")
    print(", ".join(str(n) for n in picks))
    print("Chosen by looking at the goals of only "
          f"{len(labelled)} plans, guided by a random forest on the inputs.")
    for d, n, _ in scored[:3]:
        print(f"row {n}: score={d:.4f}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
