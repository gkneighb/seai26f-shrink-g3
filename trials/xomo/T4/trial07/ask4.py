import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, score_rows
from ask2 import build_features


def run(path):
    header, data = load(path)
    X = build_features(header, data)
    N = len(data)
    flagged = []
    model = None
    last_fit = -100
    warm = 12
    thr = None
    for i in range(N):
        prior = data[:i]
        if i >= warm:
            try:
                gi, vals, scores = score_rows(header, prior)
            except ValueError:
                scores = {}
            if len(scores) >= warm:
                idx = sorted(scores)
                if model is None or len(idx) - last_fit >= max(3, len(idx) // 10):
                    Xp = X[idx]
                    med = np.nanmedian(Xp, axis=0)
                    med = np.where(np.isnan(med), 0.0, med)
                    Xf = np.where(np.isnan(Xp), med, Xp)
                    y = np.array([scores[n] for n in idx])
                    model = RandomForestRegressor(n_estimators=100, random_state=1,
                                                  min_samples_leaf=2, n_jobs=-1)
                    model.fit(Xf, y)
                    cur_med = med
                    thr = float(np.quantile(y, 0.25))
                    last_fit = len(idx)
                x = np.where(np.isnan(X[i]), cur_med, X[i]).reshape(1, -1)
                pred = float(model.predict(x)[0])
                if pred <= thr:
                    flagged.append(i)
    return flagged, N


def main():
    flagged, N = run(sys.argv[1])
    print(f"Processed {N} plans in arrival order; flagged {len(flagged)} as likely top-quarter plans "
          "(predicted from inputs only, using earlier plans' goals).")
    print("Flagged rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
