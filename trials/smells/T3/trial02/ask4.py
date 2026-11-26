import sys
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    goals_idx = [i for i, h in enumerate(header) if h.endswith("+")]
    feat_idx = [i for i, h in enumerate(header)
                if i not in goals_idx and not h.endswith("X") and h[:1].isupper()]
    X, Y = [], []
    for r in rows:
        def val(i):
            try:
                v = r[i].strip()
                if v == "?" or v == "":
                    return np.nan
                return float(v)
            except Exception:
                return np.nan
        X.append([val(i) for i in feat_idx])
        g = [val(i) for i in goals_idx]
        Y.append(sum(0.0 if np.isnan(x) else x for x in g))
    return np.array(X, dtype=float), np.array(Y, dtype=float)


def stream(X, Y, warmup=20, retrain_every=10):
    flagged = []
    hist_preds = []
    model = None
    med = None
    last_train = 0
    for i in range(len(X)):
        if i >= warmup and (model is None or i - last_train >= retrain_every):
            Xt = X[:i]
            med = np.nanmedian(Xt, axis=0)
            med = np.where(np.isnan(med), 0.0, med)
            Xf = np.where(np.isnan(Xt), med, Xt)
            if Y[:i].max() > Y[:i].min():
                model = RandomForestRegressor(n_estimators=60, min_samples_leaf=2,
                                              random_state=0, n_jobs=1)
                model.fit(Xf, Y[:i])
            last_train = i
        if model is None:
            continue
        x = np.where(np.isnan(X[i]), med, X[i]).reshape(1, -1)
        p = float(model.predict(x)[0])
        if len(hist_preds) >= 10:
            thr = np.quantile(hist_preds, 0.75)
            if p >= thr and p > 0:
                flagged.append(i)
        hist_preds.append(p)
    return flagged


def main():
    path = sys.argv[1]
    X, Y = load(path)
    flagged = stream(X, Y)
    n = len(X)
    if flagged:
        hit = float(np.mean(Y[flagged]))
    else:
        hit = 0.0
    print(f"Rows: {n}; flagged {len(flagged)} as likely worst offenders (LM+/FE+ smells).")
    print(f"Mean actual smell score of flagged rows: {hit:.3f}; overall mean: {float(Y.mean()) if n else 0:.3f}")
    if len(sys.argv) > 2:
        fs = set(flagged)
        for a in sys.argv[2:]:
            try:
                k = int(a)
                print(f"row {k}: {'flagged' if k in fs else 'not flagged'}")
            except ValueError:
                pass
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
