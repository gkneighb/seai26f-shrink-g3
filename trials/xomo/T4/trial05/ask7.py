import sys, json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from ask1 import load
from ask2 import tofloat, build_features
from ask4 import scores_of

BUDGET = 12
INIT = 6


def look(rows, goals, k):
    r = rows[k]
    return [tofloat(r[i]) if i < len(r) else None for i in goals]


def choose(path):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    n = len(rows)
    X = build_features(header, rows)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - X.mean(axis=0)) / sd
    budget = min(BUDGET, n)
    labelled = []
    Y = {}

    def label(k):
        if k in Y:
            return
        Y[k] = look(rows, goals, k)
        labelled.append(k)

    ninit = min(INIT, budget)
    km = KMeans(n_clusters=ninit, random_state=1, n_init=10).fit(Z)
    for c in range(ninit):
        d = ((Z - km.cluster_centers_[c]) ** 2).sum(axis=1)
        for k in np.argsort(d):
            if int(k) not in Y:
                label(int(k))
                break

    while len(labelled) < budget:
        good = [k for k in labelled if all(v is not None for v in Y[k])]
        rest = [k for k in range(n) if k not in Y]
        if not rest:
            break
        if len(good) >= 3:
            s = scores_of([Y[k] for k in good])
            model = RandomForestRegressor(n_estimators=200, random_state=1, n_jobs=1)
            model.fit(X[good], s)
            pred = model.predict(X[rest])
            label(rest[int(np.argmin(pred))])
        else:
            label(rest[0])

    good = [k for k in labelled if all(v is not None for v in Y[k])]
    if good:
        s = scores_of([Y[k] for k in good])
        order = [good[i] for i in np.argsort(s, kind="stable")]
        sc = dict(zip(good, s))
    else:
        order, sc = [], {}
    return header, goals, labelled, order, sc, Y


def main():
    path = sys.argv[1]
    header, goals, labelled, order, sc, Y = choose(path)
    print("Send these %d plans for full cost review (best expected first):" % len(order))
    for k in order:
        print("row", k, "distance to ideal %.4f" % sc[k],
              {header[g]: v for g, v in zip(goals, Y[k])})
    print("Method: 6 diverse plans were costed first, then a model trained on them chose "
          "the most promising plan each round until the budget of 12 was used.")
    print("RESULT " + json.dumps({"labelled": [int(k) for k in labelled],
                                  "picks": [int(k) for k in order]}))


if __name__ == "__main__":
    main()
