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


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def build(header, data):
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if not h[0].isupper():
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            inputs.append(i)
    n = len(data)

    def col(i):
        return np.array([to_float(r[i]) if i < len(r) else np.nan for r in data])

    X = np.column_stack([col(i) for i in inputs]) if inputs else np.zeros((n, 0))
    Y = np.column_stack([col(i) for i in goals])
    keep = []
    for j in range(X.shape[1]):
        c = X[:, j]
        if np.all(np.isnan(c)) or np.nanstd(c) == 0:
            continue
        keep.append(j)
    X = X[:, keep]
    for j in range(X.shape[1]):
        c = X[:, j]
        c[np.isnan(c)] = np.nanmedian(c)
    return X, Y, [header[i] for i in goals]


def score(X, Y):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import cross_val_predict, KFold
    n = len(Y)
    Z = np.zeros((n, Y.shape[1]))
    for k in range(Y.shape[1]):
        y = Y[:, k].copy()
        if np.all(np.isnan(y)):
            continue
        y[np.isnan(y)] = np.nanmedian(y)
        if np.all(y > 0):
            y = np.log(y)
        model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                      random_state=0, n_jobs=-1)
        folds = KFold(n_splits=min(5, n), shuffle=True, random_state=0)
        pred = cross_val_predict(model, X, y, cv=folds)
        r = y - pred
        med = np.median(r)
        mad = np.median(np.abs(r - med)) * 1.4826
        if mad == 0:
            mad = np.std(r) or 1.0
        Z[:, k] = (r - med) / mad
    return np.sqrt((Z ** 2).sum(axis=1)), Z


def main():
    path = sys.argv[1]
    header, data = load(path)
    X, Y, gnames = build(header, data)
    s, Z = score(X, Y)
    order = list(np.argsort(-s))
    top = [int(i) for i in order[:5]]
    print("Plans whose goal values (%s) least fit what the plan's inputs predict:"
          % ", ".join(gnames))
    for i in top:
        detail = ", ".join("%s z=%.1f" % (g, Z[i, k]) for k, g in enumerate(gnames))
        print("row %d: strangeness %.2f (%s)" % (i, s[i], detail))
    if len(sys.argv) > 2:
        for a in sys.argv[2:]:
            try:
                i = int(a)
                print("row %d: strangeness %.2f" % (i, s[i]))
            except (ValueError, IndexError):
                pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
