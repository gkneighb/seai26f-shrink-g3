import sys
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def parse(v):
    v = v.strip()
    if v == "?" or v == "":
        return np.nan
    try:
        return float(v)
    except ValueError:
        l = v.lower()
        if l in ("true", "yes"):
            return 1.0
        if l in ("false", "no"):
            return 0.0
        return float(abs(hash(v)) % 1000)


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat_idx = [i for i in range(len(header)) if i not in goal_idx and i not in ignore
                and header[i][:1].isupper()]
    X = np.array([[parse(x[i]) for i in feat_idx] for x in rows], dtype=float)
    Y = np.array([[parse(x[i]) for i in goal_idx] for x in rows], dtype=float)
    Y = np.nan_to_num(Y)
    return X, Y.sum(axis=1)


def run(path, subset=None):
    X, s = load(path)
    if subset is not None:
        ids = [i for i in subset if 0 <= i < len(X)]
    else:
        ids = list(range(len(X)))
    X = np.nan_to_num(X, nan=0.0)
    flagged = []
    model = None
    thr = None
    seen_X, seen_y = [], []
    for k, i in enumerate(ids):
        n = len(seen_X)
        if n >= 20 and (model is None or n % 10 == 0):
            A = np.array(seen_X)
            y = np.array(seen_y)
            model = RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                          oob_score=True, random_state=0, n_jobs=-1)
            model.fit(A, y)
            oob = np.nan_to_num(model.oob_prediction_)
            thr = np.quantile(oob, 0.75)
        if model is not None:
            p = model.predict(X[i:i + 1])[0]
            if p >= thr and p > 0:
                flagged.append(i)
        seen_X.append(X[i])
        seen_y.append(s[i])
    print("Flagged %d of %d rows as likely worst offenders (LM+/FE+ smells)." % (len(flagged), len(ids)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    sub = None
    if len(sys.argv) > 2:
        try:
            sub = [int(a) for a in sys.argv[2:]]
        except ValueError:
            sub = None
    run(sys.argv[1], sub)
