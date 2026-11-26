import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    return header, [r for r in rows[1:] if r]


def to_float(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def build(header, data):
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if not h[0].isupper():
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append(i)
        else:
            inputs.append(i)
    n = len(data)

    def col(i):
        return np.array([to_float(r[i]) if i < len(r) else np.nan for r in data])

    X = np.column_stack([col(i) for i in inputs])
    Y = np.column_stack([col(i) for i in goals])
    keep = [j for j in range(X.shape[1]) if np.isfinite(X[:, j]).any()
            and np.nanstd(X[:, j]) > 0]
    X = X[:, keep]
    for j in range(X.shape[1]):
        m = np.nanmedian(X[:, j])
        X[np.isnan(X[:, j]), j] = m
    for j in range(Y.shape[1]):
        m = np.nanmedian(Y[:, j])
        Y[np.isnan(Y[:, j]), j] = m
    return X, Y, [header[i] for i in goals]


def robust_z(r):
    med = np.median(r)
    mad = np.median(np.abs(r - med)) * 1.4826
    if mad == 0:
        mad = np.std(r) or 1.0
    return (r - med) / mad


def score(X, Y):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import cross_val_predict
    n = X.shape[0]
    total = np.zeros(n)
    for j in range(Y.shape[1]):
        y = Y[:, j]
        if np.all(y > 0):
            y = np.log(y)
        model = RandomForestRegressor(n_estimators=200, random_state=0,
                                      min_samples_leaf=2, n_jobs=-1)
        folds = min(10, n)
        pred = cross_val_predict(model, X, y, cv=folds)
        z = robust_z(y - pred)
        total += np.minimum(z ** 2, 400)
    return total


def main():
    path = sys.argv[1]
    header, data = load(path)
    X, Y, gnames = build(header, data)
    s = score(X, Y)
    cand = list(range(len(data)))
    if len(sys.argv) > 2:
        try:
            sel = [int(a.strip(",[]")) for a in sys.argv[2:] if a.strip(",[]")]
            sel = [r for r in sel if 0 <= r < len(data)]
            if sel:
                cand = sel
        except ValueError:
            pass
    order = sorted(cand, key=lambda i: -s[i])[:5]
    print("Rows whose goals (%s) least fit what their inputs predict:" % ", ".join(gnames))
    for r in order:
        print("row %d: strangeness score %.2f" % (r, s[r]))
    print("RESULT " + json.dumps({"strange": [int(r) for r in order]}))


if __name__ == "__main__":
    main()
