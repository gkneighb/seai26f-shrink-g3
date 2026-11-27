import sys
import json

import numpy as np

from ask1 import load, score_rows
from ask2 import feature_columns, build_features

BUDGET = 12
INIT = 6


def farthest_init(Z, k):
    n = len(Z)
    center = Z.mean(axis=0)
    first = int(np.argmin(((Z - center) ** 2).sum(axis=1)))
    chosen = [first]
    d = ((Z - Z[first]) ** 2).sum(axis=1)
    while len(chosen) < k:
        nxt = int(np.argmax(d))
        if nxt in chosen:
            break
        chosen.append(nxt)
        d = np.minimum(d, ((Z - Z[nxt]) ** 2).sum(axis=1))
    return chosen


def fit_predict(X, header, data, labelled):
    from sklearn.ensemble import RandomForestRegressor
    scores, _, _ = score_rows(header, data, labelled)
    y = np.array([scores[r] for r in labelled])
    m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    m.fit(X[labelled], y)
    return scores, m.predict(X)


def choose(header, data):
    n = len(data)
    if n <= BUDGET:
        labelled = list(range(n))
        scores, _, _ = score_rows(header, data, labelled)
        picks = sorted(labelled, key=lambda r: (scores[r], r))
        return labelled, picks, scores, {}
    cols = feature_columns(header)
    X = build_features(header, data, cols)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    labelled = farthest_init(Z, INIT)
    while len(labelled) < BUDGET:
        scores, pred = fit_predict(X, header, data, labelled)
        ls = set(labelled)
        best = min((r for r in range(n) if r not in ls),
                   key=lambda r: (pred[r], r))
        labelled.append(best)
    scores, pred = fit_predict(X, header, data, labelled)
    ls = set(labelled)
    est = {}
    for r in range(n):
        est[r] = scores[r] if r in ls else float(pred[r])
    picks = sorted(range(n), key=lambda r: (est[r], r))[:BUDGET]
    return labelled, picks, scores, est


def main():
    header, data = load(sys.argv[1])
    labelled, picks, scores, est = choose(header, data)
    print(f"Costed {len(labelled)} plans (rows {sorted(labelled)}) and used them to "
          f"train a model of distance-to-ideal on the plan settings.")
    print("Send these twelve plans for review, best first:")
    for r in picks:
        tag = "costed" if r in set(labelled) else "predicted"
        v = est.get(r, scores.get(r))
        print(f"  row {r}: distance to ideal ~ {v:.4f} ({tag})")
    print("RESULT " + json.dumps({"labelled": [int(r) for r in labelled],
                                  "picks": [int(r) for r in picks]}))


if __name__ == "__main__":
    main()
