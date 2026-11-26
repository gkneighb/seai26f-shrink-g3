import sys
import json

import numpy as np

from ask1 import load
from ask2 import goal_value, build_features, GOAL


def flag_stream(path, subset=None):
    from sklearn.ensemble import RandomForestRegressor

    header, rows = load(path)
    gi = header.index(GOAL)
    order = [i for i, r in enumerate(rows) if r and not all(c.strip() == "" for c in r)]
    if subset:
        s = set(subset)
        order = [i for i in order if i in s]

    seen_rows = []      # rows that have arrived
    seen_goal = []      # goal or None
    flagged = []
    model = None
    last_fit = -10**9
    min_labeled = 8

    for pos, i in enumerate(order):
        seen_rows.append(rows[i])
        y = goal_value(rows[i], gi)
        lab = [k for k in range(pos) if seen_goal[k] is not None]
        decision = False
        if len(lab) >= min_labeled:
            X = build_features(header, seen_rows, gi)
            n = len(lab)
            step = 1 if n < 200 else 10
            if model is None or n - last_fit >= step or model.n_features_in_ != X.shape[1]:
                ys = np.array([seen_goal[k] for k in lab])
                yt = np.log(ys) if np.all(ys > 0) else ys
                model = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1)
                model.fit(X[lab], yt)
                model_log = bool(np.all(ys > 0))
                last_fit = n
            ys = np.array([seen_goal[k] for k in lab])
            p = float(model.predict(X[pos:pos + 1])[0])
            if model_log:
                p = float(np.exp(p))
            thr = np.quantile(ys, 0.25)
            decision = p <= thr
        if decision:
            flagged.append(i)
        seen_goal.append(y)

    return flagged


def main(path, subset=None):
    flagged = flag_stream(path, subset)
    print(f"Flagged {len(flagged)} configs as likely to be in the cheapest quarter:")
    for i in flagged:
        print(f"  row {i}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    sub = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(sys.argv[1], sub)
