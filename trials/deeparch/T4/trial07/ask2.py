import sys
import json

import numpy as np

from ask1 import load

GOAL = "Aws-theano-"


def to_float(s):
    s = s.strip()
    if s == "" or s == "?":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def build(header, rows):
    gi = header.index(GOAL)
    feat_idx = [i for i, h in enumerate(header)
                if i != gi and not h.endswith("X")]
    train_X, train_y, test = [], [], []
    for n, r in enumerate(rows):
        if len(r) < len(header):
            r = list(r) + ["?"] * (len(header) - len(r))
        y = to_float(r[gi])
        x = [to_float(r[i]) for i in feat_idx]
        if y is None:
            test.append((n, x))
        else:
            train_X.append(x)
            train_y.append(y)
    return feat_idx, train_X, train_y, test


def impute(X, medians):
    out = []
    for x in X:
        out.append([medians[j] if v is None else v for j, v in enumerate(x)])
    return np.array(out, dtype=float)


def predict(train_X, train_y, test):
    nf = len(test[0][1]) if test else (len(train_X[0]) if train_X else 0)
    medians = []
    for j in range(nf):
        col = [x[j] for x in train_X if x[j] is not None]
        medians.append(float(np.median(col)) if col else 0.0)
    y = np.array(train_y, dtype=float)
    if len(y) == 0:
        return {n: 0.0 for n, _ in test}
    if len(y) < 5:
        return {n: float(np.mean(y)) for n, _ in test}
    X = impute(train_X, medians)
    T = impute([x for _, x in test], medians)
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1)
    m.fit(X, y)
    p = m.predict(T)
    return {n: float(v) for (n, _), v in zip(test, p)}


def main():
    path = sys.argv[1]
    header, rows = load(path)
    feat_idx, X, y, test = build(header, rows)
    guesses = {}
    if test:
        preds = predict(X, y, test)
        for n, v in preds.items():
            guesses[str(n)] = {GOAL: v}
    print("Estimated training bill (%s) for configs to be launched:" % GOAL)
    for k, v in guesses.items():
        print(f"row {k}: estimated bill = {v[GOAL]:.4f}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
