import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, goal_indices, to_float
from ask2 import feature_indices, build_features

MIN_HIST = 20
REFIT = 10


def history_scores(header, gi, goals):
    G = np.array(goals, dtype=float)
    lo = G.min(axis=0)
    hi = G.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    Z = (G - lo) / span
    for k, i in enumerate(gi):
        if header[i].endswith("+"):
            Z[:, k] = 1 - Z[:, k]
    return np.sqrt((Z ** 2).mean(axis=1))


def stream(header, rows):
    gi = goal_indices(header)
    fi = feature_indices(header, gi)
    goals = [[to_float(r[i]) if i < len(r) else None for i in gi] for r in rows]
    known = [n for n, g in enumerate(goals) if all(v is not None for v in g)]
    flagged = []
    model = None
    thresh = None
    last_fit = -10**9
    seen_known = []
    for n in range(len(rows)):
        hist = [m for m in seen_known]
        if len(hist) >= MIN_HIST:
            X = build_features(header, rows[:n + 1], fi)
            if model is None or len(hist) - last_fit >= REFIT:
                y = history_scores(header, gi, [goals[m] for m in hist])
                model = RandomForestRegressor(n_estimators=100, random_state=0,
                                              min_samples_leaf=2, oob_score=True,
                                              bootstrap=True, n_jobs=1)
                model.fit(X[hist], y)
                oob = np.asarray(model.oob_prediction_)
                thresh = float(np.quantile(oob, 0.25))
                last_fit = len(hist)
            pred = float(model.predict(X[n:n + 1])[0])
            if pred <= thresh:
                flagged.append(n)
        if n in set(known) if False else all(v is not None for v in goals[n]):
            seen_known.append(n)
    return flagged


def main():
    path = sys.argv[1]
    header, rows = load(path)
    flagged = stream(header, rows)
    print(f"Processed {len(rows)} arriving plans in file order; "
          f"flagged {len(flagged)} as likely top-quarter plans "
          f"(model trained only on earlier plans).")
    print("Flagged rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
