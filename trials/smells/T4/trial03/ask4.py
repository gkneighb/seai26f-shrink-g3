import sys
import json

from ask1 import load
from ask2 import build


def run(path, warmup=20, every=10):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    header, rows = load(path)
    goals, X, G, train_unused, test_unused = build(header, rows)
    n = len(rows)
    score = np.nansum(G, axis=1)
    known = ~np.isnan(G).any(axis=1)

    flagged = []
    model = None
    thr = None
    last_fit = 0
    for i in range(n):
        # decide for row i using rows < i only
        idx = [k for k in range(i) if known[k]]
        if len(idx) >= warmup and (model is None or len(idx) - last_fit >= every):
            model = RandomForestRegressor(n_estimators=100, random_state=0,
                                          oob_score=True, n_jobs=-1,
                                          min_samples_leaf=2)
            model.fit(X[idx], score[idx])
            oob = np.asarray(model.oob_prediction_)
            thr = float(np.quantile(oob, 0.75))
            last_fit = len(idx)
        if model is not None:
            p = float(model.predict(X[i:i + 1])[0])
            if p >= thr and p > 0 and len(flagged) < 0.25 * (i + 1) + 1:
                flagged.append(i)
    return flagged, n


def main():
    path = sys.argv[1]
    flagged, n = run(path)
    print(f"Processed {n} arriving methods; flagged {len(flagged)} as likely worst offenders "
          "(long method / feature envy), using only earlier rows and their labels.")
    print("Flagged rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
