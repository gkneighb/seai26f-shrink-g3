import sys, csv, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def to_f(v):
    v = v.strip()
    if v == '?' or v == '':
        return np.nan
    l = v.lower()
    if l == 'true':
        return 1.0
    if l == 'false':
        return 0.0
    try:
        return float(v)
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline='') as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    goals = [i for i, h in enumerate(header) if h.endswith('+')]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith('X') and h[:1].isupper()]
    X = np.array([[to_f(row[i]) for i in feats] for row in rows], dtype=float)
    Y = np.array([[to_f(row[i]) for i in goals] for row in rows], dtype=float)
    y = np.nansum(Y, axis=1)
    return X, y


def run(path):
    X, y = load(path)
    n = len(y)
    flagged = []
    warm = 20
    model = None
    oob = None
    med = None
    last_fit = -1
    for i in range(n):
        if i < warm:
            continue
        if model is None or i - last_fit >= 10:
            Xp = X[:i]
            med = np.nanmedian(Xp, axis=0)
            med = np.where(np.isnan(med), 0, med)
            Xf = np.where(np.isnan(Xp), med, Xp)
            model = RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                          oob_score=True, bootstrap=True,
                                          random_state=0, n_jobs=-1)
            model.fit(Xf, y[:i])
            oob = np.array(model.oob_prediction_)
            last_fit = i
        xi = np.where(np.isnan(X[i]), med, X[i]).reshape(1, -1)
        p = model.predict(xi)[0]
        thr = np.quantile(oob, 0.75)
        if p > thr or (p >= thr and p > 0 and np.mean(oob >= p) <= 0.25):
            flagged.append(i)
    print(f"Rows: {n}; flagged {len(flagged)} likely worst offenders (high Is_LM+/Is_FE+).")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
