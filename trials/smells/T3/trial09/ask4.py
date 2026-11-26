import sys, csv, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def val(s):
    s = s.strip()
    if s == "?" or s == "":
        return float("nan")
    try:
        return float(s)
    except ValueError:
        l = s.lower()
        if l in ("true", "yes", "t"):
            return 1.0
        if l in ("false", "no", "f"):
            return 0.0
        return float("nan")


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    X = np.array([[val(x[i]) for i in feats] for x in rows], dtype=float)
    y = np.array([sum(np.nan_to_num(val(x[i])) for i in goals) for x in rows], dtype=float)
    return X, y


def run(path):
    X, y = load(path)
    X = np.nan_to_num(X, nan=0.0)
    n = len(y)
    warm = 20
    model = None
    preds = []
    flagged = []
    for i in range(n):
        if i >= warm:
            if model is None or (i - warm) % 10 == 0:
                model = RandomForestRegressor(n_estimators=60, min_samples_leaf=2,
                                              random_state=0, n_jobs=1)
                model.fit(X[:i], y[:i])
            p = float(model.predict(X[i:i + 1])[0])
            if preds:
                q = np.percentile(preds, 75)
                if p >= q and p > 0:
                    flagged.append(i)
            preds.append(p)
    print("Flagged %d of %d rows as likely worst offenders (high Is_LM+ / Is_FE+)." % (len(flagged), n))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
