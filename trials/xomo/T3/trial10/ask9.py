import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    return header, [r for r in rows[1:] if r]


def to_num(v):
    try:
        v = v.strip()
        if v == "?" or v == "":
            return float("nan")
        return float(v)
    except Exception:
        return None


def build(header, data):
    import numpy as np
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            if h[0].isupper():
                goals.append(i)
            continue
        if h[0].isupper():
            inputs.append(i)
    def col(i):
        vals = [to_num(r[i]) if i < len(r) else float("nan") for r in data]
        return vals
    Xc = []
    for i in inputs:
        c = col(i)
        if any(v is None for v in c):
            continue
        Xc.append(c)
    Yc = []
    for i in goals:
        c = col(i)
        if any(v is None for v in c):
            continue
        Yc.append(c)
    X = np.array(Xc, dtype=float).T if Xc else np.zeros((len(data), 0))
    Y = np.array(Yc, dtype=float).T
    for M in (X, Y):
        for j in range(M.shape[1]):
            m = np.isnan(M[:, j])
            if m.any():
                med = np.nanmedian(M[:, j]) if (~m).any() else 0.0
                M[m, j] = med
    return X, Y, [header[i] for i in goals]


def score(X, Y):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import cross_val_predict
    n = len(Y)
    total = np.zeros(n)
    for j in range(Y.shape[1]):
        y = Y[:, j]
        if y.min() > 0:
            y = np.log(y)
        if np.std(y) == 0:
            continue
        k = min(10, n)
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                   random_state=1, n_jobs=-1)
        p = cross_val_predict(rf, X, y, cv=k)
        r = y - p
        med = np.median(r)
        mad = np.median(np.abs(r - med)) * 1.4826
        if mad == 0:
            mad = np.std(r) or 1.0
        z = (r - med) / mad
        total += z ** 2
    return np.sqrt(total)


def main():
    import numpy as np
    header, data = load(sys.argv[1])
    X, Y, goals = build(header, data)
    s = score(X, Y)
    order = list(np.argsort(-s))
    top = [int(i) for i in order[:5]]
    print("Rows whose goals (%s) least fit what their plan inputs predict:" % ", ".join(goals))
    for i in top:
        print("row %d: strangeness %.2f  %s" % (i, s[i], dict(zip(goals, Y[i].tolist()))))
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    for i in extra:
        if 0 <= i < len(s):
            print("requested row %d: strangeness %.2f" % (i, s[i]))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
