import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import build, impute

WARMUP = 20
REFIT = 5


def stream(header, rows):
    goals, feats, X, Y = build(header, rows)
    n = len(rows)
    y = []
    for i in range(n):
        vals = [Y[g][i] for g in goals]
        if any(v is None for v in vals) or not vals:
            y.append(None)
        else:
            y.append(float(sum(vals)))
    flagged = []
    model = None
    thr = None
    ref = None
    for i in range(n):
        if i >= WARMUP and feats:
            if model is None or i % REFIT == 0:
                tr = [j for j in range(i) if y[j] is not None]
                model = None
                if len(tr) >= WARMUP:
                    Xt = X[tr]
                    yt = np.array([y[j] for j in tr])
                    if yt.std() > 0:
                        ref = Xt
                        m = RandomForestRegressor(n_estimators=100, random_state=0,
                                                  n_jobs=-1, min_samples_leaf=2,
                                                  oob_score=True)
                        m.fit(impute(Xt, Xt), yt)
                        oob = m.oob_prediction_
                        thr = float(np.quantile(oob[~np.isnan(oob)], 0.75))
                        model = m
            if model is not None:
                p = float(model.predict(impute(X[[i]], ref))[0])
                if p > thr or (p >= thr and p > 0):
                    flagged.append(i)
    return flagged


def main():
    path = sys.argv[1]
    header, rows = load(path)
    flagged = stream(header, rows)
    print("Flagged %d of %d arriving methods as likely worst offenders (top quarter):"
          % (len(flagged), len(rows)))
    print("rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
