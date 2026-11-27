import sys
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append((i, 1.0 if h.endswith("+") else -1.0))
        else:
            feats.append((i, h[0].isupper()))
    return feats, goals


def num(v):
    v = v.strip()
    if v == "?" or v == "":
        return np.nan
    try:
        return float(v)
    except ValueError:
        return np.nan


def build(header, rows):
    feats, goals = roles(header)
    codes = [dict() for _ in feats]
    X = []
    G = []
    for r in rows:
        x = []
        for k, (i, isnum) in enumerate(feats):
            v = r[i] if i < len(r) else "?"
            if isnum:
                x.append(num(v))
            else:
                v = v.strip()
                if v == "?" or v == "":
                    x.append(np.nan)
                else:
                    x.append(float(codes[k].setdefault(v, len(codes[k]))))
        X.append(x)
        G.append([num(r[i]) * (1 if s < 0 else -1) if i < len(r) else np.nan for i, s in goals])
    return np.array(X, float).reshape(len(rows), -1), np.array(G, float).reshape(len(rows), -1)


def scores(G):
    lo = np.nanmin(G, axis=0)
    hi = np.nanmax(G, axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    N = (G - lo) / span
    N = np.where(np.isnan(N), 0.5, N)
    return N.mean(axis=1)


def run(path):
    header, rows = load(path)
    X, G = build(header, rows)
    X = np.where(np.isnan(X), -1.0, X)
    n = len(rows)
    flagged = []
    model = None
    thr = None
    last_fit = 0
    warm = 12
    for i in range(n):
        if i >= warm:
            if model is None or i - last_fit >= max(5, i // 20):
                s = scores(G[:i])
                model = RandomForestRegressor(n_estimators=60, min_samples_leaf=2,
                                              random_state=0, n_jobs=1)
                model.fit(X[:i], s)
                pred_hist = model.predict(X[:i])
                thr = np.quantile(pred_hist, 0.25)
                last_fit = i
            p = model.predict(X[i:i + 1])[0]
            if p <= thr:
                flagged.append(i)
    print("Rows flagged as likely top-quarter plans (lowest combined effort, months, defects, risk):")
    print(flagged)
    print("Flagged %d of %d rows" % (len(flagged), n))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
