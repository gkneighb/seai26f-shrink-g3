import sys
import json

import numpy as np

from ask1 import load
from ask2 import goal_value, build_features, GOAL

BUDGET = 12
N_INIT = 5


def choose(path, subset=None):
    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestRegressor

    header, rows = load(path)
    gi = header.index(GOAL)
    valid = [i for i, r in enumerate(rows) if r and not all(c.strip() == "" for c in r)]
    if subset:
        s = set(subset)
        valid = [i for i in valid if i in s]
    if not valid:
        print("No rows available.")
        return [], []

    X = build_features(header, rows, gi)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    Zv = Z[valid]

    budget = min(BUDGET, len(valid))
    n_init = min(N_INIT, budget)

    # initial diverse design
    chosen = []
    if n_init >= len(valid):
        chosen = list(valid)
    else:
        km = KMeans(n_clusters=n_init, n_init=10, random_state=0).fit(Zv)
        for c in km.cluster_centers_:
            d = np.linalg.norm(Zv - c, axis=1)
            for k in np.argsort(d):
                if valid[k] not in chosen:
                    chosen.append(valid[k])
                    break

    labels = {}
    for i in chosen:
        labels[i] = goal_value(rows[i], gi)

    while len(labels) < budget:
        lab = [i for i in labels if labels[i] is not None]
        rest = [i for i in valid if i not in labels]
        if not rest:
            break
        if len(lab) < 3:
            nxt = rest[0]
        else:
            y = np.array([labels[i] for i in lab])
            use_log = bool(np.all(y > 0))
            yt = np.log(y) if use_log else y
            model = RandomForestRegressor(n_estimators=300, random_state=len(labels))
            model.fit(X[lab], yt)
            per = np.array([t.predict(X[rest]) for t in model.estimators_])
            mu, sg = per.mean(axis=0), per.std(axis=0)
            nxt = rest[int(np.argmin(mu - 1.0 * sg))]
        labels[nxt] = goal_value(rows[nxt], gi)

    labelled = list(labels.keys())
    known = sorted([i for i in labelled if labels[i] is not None], key=lambda i: labels[i])
    unknown = [i for i in labelled if labels[i] is None]
    picks = known + unknown
    print(f"Looked at the bill of {len(labelled)} configs; recommended runs, cheapest first:")
    for i in known:
        print(f"  row {i}: bill {labels[i]:.4g}")
    for i in unknown:
        print(f"  row {i}: bill unknown")
    return labelled, picks


def main(path, subset=None):
    labelled, picks = choose(path, subset)
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    sub = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(sys.argv[1], sub)
