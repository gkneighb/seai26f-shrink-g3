import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import to_num
from ask2 import build

MIN_HIST = 12


def score_all(G, signs):
    lo = G.min(axis=0)
    hi = G.max(axis=0)
    rng = np.where(hi - lo > 0, hi - lo, 1.0)
    N = (G - lo) / rng
    for k, s in enumerate(signs):
        if s > 0:
            N[:, k] = 1 - N[:, k]
    return np.sqrt((N ** 2).mean(axis=1))


def run(path):
    header, rows, goals, feats = build(path)
    signs = [1 if header[i].endswith("+") else -1 for i in goals]
    hist_X, hist_G = [], []
    flagged = []
    model = None
    thresh = None
    last_fit = 0
    for n, r in enumerate(rows):
        x = [to_num(r[i]) if i < len(r) else None for i in feats]
        x = [np.nan if v is None else v for v in x]
        g = [to_num(r[i]) if i < len(r) else None for i in goals]
        # decide before seeing goals
        if len(hist_X) >= MIN_HIST:
            H = len(hist_X)
            if model is None or H - last_fit >= (1 if H < 40 else 5):
                X = np.array(hist_X, float)
                med = np.nanmedian(X, axis=0)
                med = np.where(np.isnan(med), 0, med)
                Xf = np.where(np.isnan(X), med, X)
                y = score_all(np.array(hist_G, float), signs)
                model = RandomForestRegressor(n_estimators=60, random_state=1,
                                              oob_score=True, bootstrap=True, n_jobs=1)
                model.fit(Xf, y)
                oob = model.oob_prediction_
                thresh = float(np.quantile(oob, 0.25))
                model_med = med
                last_fit = H
            xv = np.array(x, float)
            xv = np.where(np.isnan(xv), model_med, xv)
            p = float(model.predict(xv.reshape(1, -1))[0])
            if p <= thresh:
                flagged.append(n)
        if all(v is not None for v in g):
            hist_X.append(x)
            hist_G.append(g)
    return flagged, len(rows)


def main():
    path = sys.argv[1]
    flagged, total = run(path)
    print(f"Processed {total} plans in arrival order.")
    print("Each plan was judged on its inputs only, using a random forest trained on earlier plans' outcomes;")
    print("flagged if predicted to land in the best quarter (combined effort, months, defects, risk).")
    print(f"Flagged {len(flagged)} plans: {flagged}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
