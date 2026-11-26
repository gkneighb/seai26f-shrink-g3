import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL


def stream(header, rows, warmup=8, refit_every=5):
    gi = header.index(GOAL)
    feat_idx = [i for i, h in enumerate(header)
                if i != gi and not h.endswith("X")]
    hist_X, hist_y = [], []
    flagged = []
    model = None
    medians = None
    last_fit = 0
    from sklearn.ensemble import RandomForestRegressor

    def imp(x):
        return [medians[j] if v is None else v for j, v in enumerate(x)]

    for n, r in enumerate(rows):
        if len(r) < len(header):
            r = list(r) + ["?"] * (len(header) - len(r))
        x = [to_float(r[i]) for i in feat_idx]

        # decide using only earlier rows
        if len(hist_y) >= warmup:
            if model is None or len(hist_y) - last_fit >= refit_every:
                medians = []
                for j in range(len(feat_idx)):
                    col = [h[j] for h in hist_X if h[j] is not None]
                    medians.append(float(np.median(col)) if col else 0.0)
                X = np.array([imp(h) for h in hist_X], dtype=float)
                model = RandomForestRegressor(n_estimators=100,
                                              random_state=0, n_jobs=1)
                model.fit(X, np.array(hist_y))
                last_fit = len(hist_y)
            pred = float(model.predict(np.array([imp(x)], dtype=float))[0])
            thr = float(np.quantile(hist_y, 0.25))
            if pred <= thr:
                flagged.append(n)

        # then learn from the row's goal
        y = to_float(r[gi])
        if y is not None:
            hist_X.append(x)
            hist_y.append(y)
    return flagged


def main():
    path = sys.argv[1]
    header, rows = load(path)
    flagged = stream(header, rows)
    print("Configs flagged as likely cheap (best quarter by %s) on arrival:" % GOAL)
    for n in flagged:
        print(f"row {n}")
    print(f"{len(flagged)} of {len(rows)} rows flagged.")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
