import sys
import json
import numpy as np

from ask1 import load, to_num, rank
from ask2 import build, vec


def features(header, data):
    gi, feat = build(header, data)
    X = np.array([[np.nan if v is None else v for v in vec(r, feat)] for r in data], float)
    med = np.nanmedian(X, axis=0) if len(X) else np.zeros(len(feat))
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    sd = X.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return (X - X.mean(axis=0)) / sd


def initial(Z, k):
    n = len(Z)
    c = Z.mean(axis=0)
    first = int(np.argmin(((Z - c) ** 2).sum(axis=1)))
    chosen = [first]
    d = ((Z - Z[first]) ** 2).sum(axis=1)
    while len(chosen) < min(k, n):
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, ((Z - Z[j]) ** 2).sum(axis=1))
    return chosen


def labelled_scores(header, data, labelled):
    _, scored = rank(header, data, set(labelled))
    return {n: d for d, n, _ in scored}


def predict(Z, sc):
    from sklearn.ensemble import RandomForestRegressor
    ids = list(sc.keys())
    m = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=1)
    m.fit(Z[ids], np.array([sc[i] for i in ids]))
    return m.predict(Z)


def select(header, data, budget=12, k=12):
    Z = features(header, data)
    n = len(data)
    labelled = initial(Z, 6)
    while len(labelled) < min(budget, n):
        sc = labelled_scores(header, data, labelled)
        if len(sc) < 3:
            rest = [i for i in initial(Z, n) if i not in labelled]
            labelled.append(rest[0])
            continue
        p = predict(Z, sc)
        order = [int(i) for i in np.argsort(p) if int(i) not in labelled]
        take = min(2, budget - len(labelled), len(order))
        if take == 0:
            break
        labelled.extend(order[:take])
    sc = labelled_scores(header, data, labelled)
    if len(sc) >= 3:
        p = predict(Z, sc)
    else:
        p = np.zeros(n)
    final = []
    for i in range(n):
        final.append((sc[i] if i in sc else float(p[i]), i))
    final.sort()
    picks = [i for _, i in final[:k]]
    return labelled, picks, sc


def main():
    header, data = load(sys.argv[1])
    labelled, picks, sc = select(header, data)
    print("Looked at the goals of %d plans, then predicted the rest with a random forest." % len(labelled))
    print("Labelled rows:", labelled)
    print("Recommended twelve plans to send for review (best first):")
    for i in picks:
        tag = "checked, score %.4f" % sc[i] if i in sc else "predicted"
        print("  row %d (%s)" % (i, tag))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
