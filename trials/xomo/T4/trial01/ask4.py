import sys
import json
import numpy as np

from ask1 import load, goal_indices, to_num, rank
from ask2 import build, vec


def fit_model(X, y):
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(n_estimators=100, random_state=0, min_samples_leaf=2,
                              bootstrap=True, oob_score=True)
    m.fit(X, y)
    oob = np.asarray(m.oob_prediction_, float)
    oob = oob[~np.isnan(oob)]
    thr = float(np.quantile(oob, 0.25)) if len(oob) else float(np.quantile(y, 0.25))
    return m, thr


def run(header, data, warm=10):
    gi, feat = build(header, data)
    flagged = []
    seen = []  # rows arrived with complete goals
    model = None
    thr = None
    med = None
    last_fit = 0
    for n, r in enumerate(data):
        m = len(seen)
        if m >= warm:
            refit = model is None or m < 60 or (m - last_fit) >= 10
            if refit:
                _, scored = rank(header, data, set(seen))
                if len(scored) >= warm:
                    ids = [s[1] for s in scored]
                    y = np.array([s[0] for s in scored], float)
                    X = np.array([[np.nan if v is None else v for v in vec(data[i], feat)]
                                  for i in ids], float)
                    med = np.nanmedian(X, axis=0)
                    med = np.where(np.isnan(med), 0.0, med)
                    X = np.where(np.isnan(X), med, X)
                    try:
                        model, thr = fit_model(X, y)
                        last_fit = m
                    except Exception:
                        model = None
            if model is not None:
                x = np.array([np.nan if v is None else v for v in vec(r, feat)], float)
                x = np.where(np.isnan(x), med, x)
                p = float(model.predict(x.reshape(1, -1))[0])
                if p <= thr:
                    flagged.append(n)
        g = [to_num(r[i]) if i < len(r) else None for i in gi]
        if all(v is not None for v in g):
            seen.append(n)
    return flagged


def main():
    header, data = load(sys.argv[1])
    flagged = run(header, data)
    print("Rows flagged on arrival as likely to be among the best quarter "
          "(predicted from earlier rows only):")
    print("  %d of %d rows flagged" % (len(flagged), len(data)))
    print("  rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
