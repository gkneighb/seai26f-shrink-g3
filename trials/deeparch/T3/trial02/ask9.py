import sys
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if len(r) > 0]
    return header, data


def build(header, data):
    goal = header.index("Aws-theano-")
    feats = [i for i, h in enumerate(header)
             if i != goal and not h.endswith("X")]
    n = len(data)
    y = np.full(n, np.nan)
    for r, row in enumerate(data):
        v = row[goal].strip() if goal < len(row) else "?"
        if v != "?" and v != "":
            try:
                y[r] = float(v)
            except ValueError:
                pass
    cols = []
    for i in feats:
        raw = [(row[i].strip() if i < len(row) else "?") for row in data]
        vals = np.full(n, np.nan)
        cats = {}
        numeric = True
        for k, s in enumerate(raw):
            if s == "?" or s == "":
                continue
            try:
                vals[k] = float(s)
            except ValueError:
                numeric = False
                break
        if not numeric:
            vals = np.full(n, np.nan)
            for k, s in enumerate(raw):
                if s == "?" or s == "":
                    continue
                vals[k] = cats.setdefault(s, len(cats))
        med = np.nanmedian(vals) if np.any(~np.isnan(vals)) else 0.0
        vals = np.where(np.isnan(vals), med, vals)
        cols.append(vals)
    X = np.column_stack(cols)
    return X, y


def score(X, y):
    ok = ~np.isnan(y)
    idx = np.where(ok)[0]
    Xo, yo = X[idx], y[idx]
    pred = np.zeros(len(idx))
    k = min(10, len(idx))
    kf = KFold(n_splits=k, shuffle=True, random_state=0)
    for tr, te in kf.split(Xo):
        m = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                  random_state=0, n_jobs=-1)
        m.fit(Xo[tr], yo[tr])
        pred[te] = m.predict(Xo[te])
    res = yo - pred
    med = np.median(res)
    mad = np.median(np.abs(res - med)) * 1.4826 or (np.std(res) or 1.0)
    z = np.abs(res - med) / mad
    full = np.zeros(len(y))
    full[idx] = z
    return full, pred, idx


def main():
    path = sys.argv[1]
    header, data = load(path)
    X, y = build(header, data)
    z, pred, idx = score(X, y)
    order = np.argsort(-z)
    top = [int(i) for i in order[:5]]
    predfull = np.full(len(y), np.nan)
    predfull[idx] = pred
    print("Rows whose bill is least consistent with their settings "
          "(out-of-fold random forest residuals, robust z-score):")
    for r in top:
        print(f"row {r}: bill={y[r]:.4g} expected={predfull[r]:.4g} z={z[r]:.2f}")
    if len(sys.argv) > 2:
        for a in sys.argv[2:]:
            try:
                r = int(a)
                print(f"requested row {r}: bill={y[r]:.4g} "
                      f"expected={predfull[r]:.4g} z={z[r]:.2f}")
            except (ValueError, IndexError):
                pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
