import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, find_goal
from ask2 import goal_indices, feature_indices, to_float

MIN_TRAIN = 12
REFIT_EVERY = 5


def raw_features(rows, fidx):
    """Numeric matrix with NaN for missing. Categorical codes are assigned
    in order of first appearance, so nothing depends on later rows."""
    n = len(rows)
    X = np.full((n, max(len(fidx), 1)), np.nan)
    cats = [dict() for _ in fidx]
    for i, r in enumerate(rows):
        for j, c in enumerate(fidx):
            s = r[c].strip() if c < len(r) else "?"
            if s in ("?", ""):
                continue
            v = to_float(s)
            if v is None:
                v = float(cats[j].setdefault(s, len(cats[j])))
            X[i, j] = v
    return X


def fill(Xtr, Xq):
    med = np.where(np.all(np.isnan(Xtr), axis=0), 0.0,
                   np.nanmedian(np.where(np.isnan(Xtr), np.nan, Xtr), axis=0)
                   if not np.all(np.isnan(Xtr)) else 0.0)
    A = np.where(np.isnan(Xtr), med, Xtr)
    B = np.where(np.isnan(Xq), med, Xq)
    return A, B


def stream(header, rows):
    gi = find_goal(header)
    goals = goal_indices(header)
    fidx = feature_indices(header, goals)
    X = raw_features(rows, fidx)
    known_idx, known_y = [], []
    flagged = []
    model = None
    med_state = None
    since = 0
    for i, r in enumerate(rows):
        # decide before seeing goal
        if len(known_y) >= MIN_TRAIN:
            if model is None or since >= REFIT_EVERY:
                Xtr = X[known_idx]
                with np.errstate(all="ignore"):
                    med = np.nanmedian(Xtr, axis=0)
                med = np.where(np.isnan(med), 0.0, med)
                A = np.where(np.isnan(Xtr), med, Xtr)
                model = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=1)
                model.fit(A, np.array(known_y))
                med_state = med
                since = 0
            q = np.where(np.isnan(X[i]), med_state, X[i]).reshape(1, -1)
            pred = float(model.predict(q)[0])
            thr = float(np.percentile(known_y, 25))
            if pred <= thr:
                flagged.append(i)
        # now goal revealed
        v = to_float(r[gi]) if gi < len(r) else None
        if v is not None:
            known_idx.append(i)
            known_y.append(v)
            since += 1
    return flagged


def main():
    header, rows = load(sys.argv[1])
    flagged = stream(header, rows)
    print(f"Processed {len(rows)} rows in arrival order; flagged {len(flagged)} as likely "
          f"to be among the cheapest quarter (lowest {header[find_goal(header)]}).")
    print("Flagged rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
