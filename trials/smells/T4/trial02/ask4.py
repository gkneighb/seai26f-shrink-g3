import json
import sys

import numpy as np

from ask2 import build


def score_of(G):
    return np.nansum(G, axis=1)


def online_flag(path, warmup=20, refit_every=10):
    from sklearn.ensemble import RandomForestRegressor
    header, goal_idx, X, G = build(path)
    n = len(X)
    s = score_of(G)
    known = ~np.all(np.isnan(G), axis=1)
    flagged = []
    model = None
    thr = None
    last_fit = -1
    for i in range(n):
        prev = np.array([j for j in range(i) if known[j]], dtype=int)
        if len(prev) >= warmup and len(set(s[prev])) > 1:
            if model is None or i - last_fit >= refit_every:
                model = RandomForestRegressor(n_estimators=150, random_state=0,
                                              n_jobs=-1, min_samples_leaf=2,
                                              oob_score=True, bootstrap=True)
                model.fit(X[prev], s[prev])
                oob = np.nan_to_num(model.oob_prediction_, nan=0.0)
                thr = float(np.quantile(oob, 0.75))
                last_fit = i
            p = float(model.predict(X[i:i + 1])[0])
            if p >= thr and p > 0:
                flagged.append(i)
    return flagged, n


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    flagged, n = online_flag(sys.argv[1])
    print(f"Flagged {len(flagged)} of {n} arriving methods as likely worst offenders "
          f"(long method / feature envy), using only earlier rows:")
    print(", ".join(str(i) for i in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
