import sys, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from ask1 import load
from ask2 import tofloat, build_features

MIN_HIST = 20
REFIT_EVERY = 5


def scores_of(Y):
    Y = np.array(Y, dtype=float)
    lo = Y.min(axis=0)
    hi = Y.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    Z = (Y - lo) / span
    return np.sqrt((Z ** 2).sum(axis=1) / Y.shape[1])


def run(path):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    Y = []
    for r in rows:
        Y.append([tofloat(r[i]) if i < len(r) else None for i in goals])
    known = []  # indices of rows with all goals, arrived before current
    flagged = []
    model = None
    thr = None
    since = 0
    nfeat = None
    for k in range(len(rows)):
        flag = False
        if len(known) >= MIN_HIST:
            X = build_features(header, rows[:k + 1])
            if model is None or since >= REFIT_EVERY or X.shape[1] != nfeat:
                Yk = [Y[j] for j in known]
                s = scores_of(Yk)
                thr = float(np.percentile(s, 25))
                model = RandomForestRegressor(n_estimators=100, random_state=1, n_jobs=1)
                model.fit(X[known], s)
                nfeat = X.shape[1]
                since = 0
            pred = float(model.predict(X[k:k + 1])[0])
            if pred <= thr:
                flag = True
        if flag:
            flagged.append(k)
        # goals now revealed
        if all(v is not None for v in Y[k]):
            known.append(k)
            since += 1
    return flagged, len(rows)


def main():
    path = sys.argv[1]
    flagged, n = run(path)
    print("Processed %d plans in arrival order; flagged %d as likely top-quarter plans "
          "(predicted before seeing their goals, from earlier plans only)." % (n, len(flagged)))
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
