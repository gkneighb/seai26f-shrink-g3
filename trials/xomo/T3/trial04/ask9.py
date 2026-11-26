import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def to_float(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def build(header, data):
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X") and h[-1].isupper():
            continue
        if h[-1] in "+-":
            goals.append(i)
        else:
            inputs.append(i)
    n = len(data)

    def col(i):
        return np.array([to_float(r[i].strip()) if i < len(r) else np.nan
                         for r in data])

    X_cols = []
    names = []
    for i in inputs:
        c = col(i)
        if np.isnan(c).all():
            # symbolic column: encode categories
            if header[i][0].isupper():
                continue
            vals = [r[i].strip() if i < len(r) else "?" for r in data]
            cats = sorted(set(vals) - {"?"})
            c = np.array([cats.index(v) if v in cats else np.nan for v in vals],
                         dtype=float)
            if np.isnan(c).all():
                continue
        med = np.nanmedian(c)
        c = np.where(np.isnan(c), med, c)
        if np.std(c) == 0:
            continue
        X_cols.append(c)
        names.append(header[i])
    X = np.column_stack(X_cols) if X_cols else np.zeros((n, 1))
    Y = {}
    for i in goals:
        c = col(i)
        if np.isnan(c).all():
            continue
        c = np.where(np.isnan(c), np.nanmedian(c), c)
        Y[header[i]] = c
    return X, Y, names


def residual_scores(X, y):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold
    t = np.log1p(np.maximum(y, 0)) if y.min() >= 0 else y
    pred = np.zeros(len(t))
    k = min(10, len(t))
    kf = KFold(n_splits=k, shuffle=True, random_state=1)
    for tr, te in kf.split(X):
        m = RandomForestRegressor(n_estimators=150, min_samples_leaf=2,
                                  random_state=1, n_jobs=-1)
        m.fit(X[tr], t[tr])
        pred[te] = m.predict(X[te])
    res = t - pred
    med = np.median(res)
    mad = np.median(np.abs(res - med)) * 1.4826
    if mad == 0:
        mad = np.std(res) or 1.0
    return np.abs(res - med) / mad


def analyse(path, show=None):
    header, data = load(path)
    X, Y, names = build(header, data)
    total = np.zeros(len(data))
    per = {}
    for g, y in Y.items():
        s = residual_scores(X, y)
        per[g] = s
        total += s ** 2
    total = np.sqrt(total)
    order = list(np.argsort(-total, kind="stable"))
    top = [int(i) for i in order[:5]]
    print("Plans whose goal numbers least fit their inputs "
          "(out-of-fold model residuals, robust z-scores):")
    for i in top:
        det = ", ".join("%s z=%.1f" % (g, per[g][i]) for g in per)
        print("row %d: score %.2f (%s)" % (i, total[i], det))
    if show:
        for r in show:
            if 0 <= r < len(data):
                print("row %d score %.2f rank %d" % (r, total[r], order.index(r) + 1))
    print("RESULT " + json.dumps({"strange": top}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    show = []
    for a in sys.argv[2:]:
        try:
            show.append(int(a))
        except ValueError:
            pass
    analyse(sys.argv[1], show)


if __name__ == "__main__":
    main()
