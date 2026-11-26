import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, rank
from ask2 import feature_indexes, build_matrix

WARMUP = 20


def fit_model(header, rows, X, n):
    """Train on rows[:n] (goals known), return (model, threshold) or None."""
    _, scored = rank(header, rows[:n])
    if len(scored) < WARMUP:
        return None
    idx = [s[1] for s in scored]
    y = np.array([s[0] for s in scored])
    Xt = X[idx]
    med = np.nanmedian(Xt, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xt = np.where(np.isnan(Xt), med, Xt)
    model = RandomForestRegressor(n_estimators=150, random_state=1, n_jobs=1,
                                  min_samples_leaf=2, oob_score=True)
    model.fit(Xt, y)
    oob = model.oob_prediction_
    thr = float(np.percentile(oob, 25))
    return model, thr, med


def stream(header, rows):
    fi = feature_indexes(header)
    X = build_matrix(rows, fi)
    flagged = []
    state = None
    last_fit = -1
    for n in range(len(rows)):
        if n >= WARMUP:
            step = max(1, n // 10)
            if state is None or n - last_fit >= step:
                st = fit_model(header, rows, X, n)
                if st is not None:
                    state = st
                    last_fit = n
        if state is not None:
            model, thr, med = state
            x = np.where(np.isnan(X[n]), med, X[n]).reshape(1, -1)
            p = float(model.predict(x)[0])
            if p <= thr:
                flagged.append(n)
    return flagged


def main():
    path = sys.argv[1]
    header, rows = load(path)
    flagged = stream(header, rows)
    print(f"Examined {len(rows)} plans in arrival order; each was judged only from earlier plans.")
    print("Plans flagged as likely top-quarter (predicted distance to ideal in the best 25% so far):")
    print(", ".join(str(n) for n in flagged) if flagged else "none")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
