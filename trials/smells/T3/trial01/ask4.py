import sys, csv, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def to_num(v):
    v = v.strip()
    if v in ("?", ""):
        return np.nan
    l = v.lower()
    if l in ("true", "yes"):
        return 1.0
    if l in ("false", "no"):
        return 0.0
    try:
        return float(v)
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    X = np.array([[to_num(x[i]) for i in feats] for x in rows], dtype=float)
    Y = np.array([[to_num(x[i]) for i in goals] for x in rows], dtype=float)
    Y = np.nan_to_num(Y, nan=0.0)
    return X, Y.sum(axis=1)


def run(path):
    X, y = load(path)
    X = np.where(np.isnan(X), -1.0, X)
    n = len(X)
    flagged = []
    model = None
    oob = None
    last_fit = 0
    warm = 20
    for i in range(n):
        flag = False
        if i >= warm:
            if model is None or i - last_fit >= 10:
                model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                              oob_score=True, bootstrap=True,
                                              random_state=0, n_jobs=-1)
                model.fit(X[:i], y[:i])
                oob = np.asarray(model.oob_prediction_)
                last_fit = i
            p = model.predict(X[i:i + 1])[0]
            thr = np.quantile(oob, 0.75)
            if p >= thr and p > oob.min() and len(flagged) < 0.3 * (i + 1):
                flag = True
        if flag:
            flagged.append(i)
    print("Flagged %d of %d rows as likely worst offenders" % (len(flagged), n))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
