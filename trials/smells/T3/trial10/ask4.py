import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def build(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X")]
    n = len(rows)
    X = np.full((n, len(feats)), np.nan)
    for j, c in enumerate(feats):
        numeric = header[c][:1].isupper()
        codes = {}
        for i, row in enumerate(rows):
            v = row[c].strip() if c < len(row) else "?"
            if v == "?" or v == "":
                continue
            if numeric:
                try:
                    X[i, j] = float(v)
                except ValueError:
                    pass
            else:
                X[i, j] = codes.setdefault(v, len(codes))
    y = np.zeros(n)
    for g in goals:
        sign = 1.0 if header[g].endswith("+") else -1.0
        for i, row in enumerate(rows):
            try:
                y[i] += sign * float(row[g])
            except (ValueError, IndexError):
                pass
    return X, y


def impute(Xtr, X):
    med = np.nanmedian(np.where(np.isnan(Xtr), np.nan, Xtr), axis=0)
    med = np.where(np.isnan(med), 0, med)
    X = X.copy()
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    return X


def run(path):
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(path)
    X, y = build(header, rows)
    n = len(rows)
    warm, every = 15, 10
    flagged = []
    model = None
    thr = None
    last_fit = -1
    for i in range(n):
        if i >= warm and (model is None or i - last_fit >= every):
            Xtr = X[:i]
            Xi = impute(Xtr, Xtr)
            model = RandomForestRegressor(n_estimators=60, oob_score=True,
                                          min_samples_leaf=2, random_state=0,
                                          n_jobs=-1)
            model.fit(Xi, y[:i])
            oob = np.asarray(model.oob_prediction_)
            thr = np.quantile(oob, 0.75)
            med_ref = Xtr
            last_fit = i
        if model is not None:
            xi = impute(med_ref, X[i:i + 1])
            p = model.predict(xi)[0]
            if p >= thr and p > np.min(y[:i]):
                flagged.append(i)
    print("Rows: %d, flagged: %d (target about a quarter)" % (n, len(flagged)))
    if flagged:
        hit = float(np.mean(y[flagged]))
        print("Mean goal sum of flagged: %.3f vs overall %.3f" % (hit, float(np.mean(y))))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
