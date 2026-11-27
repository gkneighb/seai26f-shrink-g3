import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import to_float, GOAL


def parse_matrix(header, rows, goal_idx):
    cols = [j for j, h in enumerate(header) if j != goal_idx and not h.endswith("X")]
    X = np.full((len(rows), len(cols)), -1.0)
    cats = {}
    for i, r in enumerate(rows):
        for ci, j in enumerate(cols):
            raw = r[j].strip() if j < len(r) else "?"
            if raw in ("?", ""):
                continue
            v = to_float(raw)
            if v is None:
                d = cats.setdefault(j, {})
                v = float(d.setdefault(raw, len(d)))
            X[i, ci] = v
    return X


def run(path, min_hist=8, refit_every=4):
    header, rows = load(path)
    gi = header.index(GOAL)
    X = parse_matrix(header, rows, gi)
    y = [to_float(r[gi]) if len(r) > gi else None for r in rows]

    flagged = []
    hist_idx = []
    model = None
    last_fit = 0
    for i in range(len(rows)):
        if len(hist_idx) >= min_hist:
            if model is None or len(hist_idx) - last_fit >= refit_every:
                model = RandomForestRegressor(n_estimators=100, random_state=0, min_samples_leaf=1)
                model.fit(X[hist_idx], np.array([y[k] for k in hist_idx]))
                last_fit = len(hist_idx)
            thr = np.quantile([y[k] for k in hist_idx], 0.25)
            pred = float(model.predict(X[i:i + 1])[0])
            if pred <= thr:
                flagged.append(i)
        # goal becomes known after the decision
        if y[i] is not None:
            hist_idx.append(i)
    return flagged


def main():
    path = sys.argv[1]
    flagged = run(path)
    print("Rows flagged as likely cheap (predicted to be in the best quarter of bills) as they arrived:")
    for i in flagged:
        print(f"row {i}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
