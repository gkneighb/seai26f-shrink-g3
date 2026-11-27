import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, to_num
from ask2 import feature_matrix
from ask4 import goal_cols, scores

BUDGET = 12
INIT = 6


def choose(path, subset=None):
    header, data = load(path)
    goals = goal_cols(header)
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X")]
    X = feature_matrix(header, data, feats)
    cand = [n for n in range(len(data)) if subset is None or n in subset]
    if not cand:
        return [], [], header, goals
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd

    labelled = []
    vals = {}

    def look(n):
        labelled.append(n)
        v = [to_num(data[n][i]) if i < len(data[n]) else None for i in goals]
        vals[n] = v if all(x is not None for x in v) else None

    # diverse start: farthest-point sampling
    first = cand[int(np.argmin(((Z[cand] - Z[cand].mean(axis=0)) ** 2).sum(axis=1)))]
    look(first)
    while len(labelled) < min(INIT, len(cand), BUDGET):
        d = np.min([((Z[cand] - Z[l]) ** 2).sum(axis=1) for l in labelled], axis=0)
        for k, n in enumerate(cand):
            if n in labelled:
                d[k] = -1
        look(cand[int(np.argmax(d))])

    def fit_predict():
        good = [n for n in labelled if vals[n] is not None]
        if len(good) < 2:
            return good, None, None
        s = scores(header, goals, [vals[n] for n in good])
        m = RandomForestRegressor(n_estimators=200, random_state=1, min_samples_leaf=1)
        m.fit(X[good], s)
        return good, s, m

    while len(labelled) < min(BUDGET, len(cand)):
        good, s, m = fit_predict()
        rest = [n for n in cand if n not in labelled]
        if not rest:
            break
        if m is None:
            d = np.min([((Z[rest] - Z[l]) ** 2).sum(axis=1) for l in labelled], axis=0)
            look(rest[int(np.argmax(d))])
        else:
            p = m.predict(X[rest])
            look(rest[int(np.argmin(p))])

    good, s, m = fit_predict()
    est = {}
    if m is not None:
        for n, sv in zip(good, s):
            est[n] = float(sv)
        rest = [n for n in cand if n not in est]
        if rest:
            p = m.predict(X[rest])
            for n, pv in zip(rest, p):
                est[n] = float(pv)
    else:
        for n in cand:
            est[n] = 0.0
    picks = sorted(est, key=lambda n: (est[n], n))[:BUDGET]
    return labelled, picks, header, goals, est, good


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(a.strip(",[]")) for a in sys.argv[2:] if a.strip(",[]"))
        except ValueError:
            subset = None
    res = choose(path, subset)
    labelled, picks = res[0], res[1]
    print(f"Send these {len(picks)} plans for full review (best first):")
    print("Rows: " + ", ".join(str(n) for n in picks))
    print(f"Goals were examined for only {len(labelled)} rows: " + ", ".join(str(n) for n in labelled))
    print("Method: diverse starting sample, then random forest on inputs picked the most promising plans next.")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
