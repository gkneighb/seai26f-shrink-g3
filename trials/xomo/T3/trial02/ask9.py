import csv
import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def to_float(v):
    try:
        v = v.strip()
        if v == "?" or v == "":
            return np.nan
        return float(v)
    except Exception:
        return np.nan


def build(header, data):
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append(i)
        elif h[0].isupper():
            inputs.append(i)
    n = len(data)

    def col(i):
        return np.array([to_float(r[i]) if i < len(r) else np.nan for r in data])

    X = np.column_stack([col(i) for i in inputs])
    Y = np.column_stack([col(i) for i in goals])
    for M in (X, Y):
        for j in range(M.shape[1]):
            c = M[:, j]
            ok = ~np.isnan(c)
            med = np.median(c[ok]) if ok.any() else 0.0
            c[~ok] = med
    keep = X.std(axis=0) > 0
    X = X[:, keep]
    return X, Y, [header[i] for i in goals]


def score(X, Y):
    n = len(X)
    k = max(2, min(10, n))
    kf = KFold(n_splits=k, shuffle=True, random_state=1)
    total = np.zeros(n)
    per = []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        if y.min() > 0:
            y = np.log(y)
        model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                      random_state=1, n_jobs=-1)
        pred = cross_val_predict(model, X, y, cv=kf)
        res = y - pred
        med = np.median(res)
        mad = np.median(np.abs(res - med)) * 1.4826
        if mad == 0:
            mad = res.std() or 1.0
        z = (res - med) / mad
        per.append(z)
        total += z ** 2
    return np.sqrt(total), per


def main():
    path = sys.argv[1]
    header, data = load(path)
    X, Y, gnames = build(header, data)
    sc, per = score(X, Y)
    order = list(np.argsort(-sc))
    top = [int(i) for i in order[:5]]
    print("Rows whose goals (%s) least fit what their plan inputs predict:" % ", ".join(gnames))
    for i in top:
        zs = ", ".join("%s z=%.1f" % (g, p[i]) for g, p in zip(gnames, per))
        print("row %d: strangeness %.2f (%s)" % (i, sc[i], zs))
    if len(sys.argv) > 2:
        for a in sys.argv[2:]:
            try:
                i = int(a)
                print("row %d: strangeness %.2f, rank %d of %d" % (i, sc[i], order.index(i) + 1, len(sc)))
            except Exception:
                pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
