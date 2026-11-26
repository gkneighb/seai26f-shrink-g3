import sys
import json

import numpy as np

from ask1 import load

GOAL = "Aws-theano-"


def to_float(v):
    v = v.strip()
    if v == "" or v == "?":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def build(header, rows):
    gi = header.index(GOAL)
    feat_idx = [k for k, h in enumerate(header)
                if k != gi and not h.endswith("X")]
    return gi, feat_idx


def predict(path):
    header, rows = load(path)
    gi, feat_idx = build(header, rows)
    train_X, train_y, test_rows = [], [], []
    for i, r in enumerate(rows):
        if len(r) <= gi:
            continue
        y = to_float(r[gi])
        x = [to_float(r[k]) if k < len(r) else None for k in feat_idx]
        if y is None:
            test_rows.append((i, x))
        else:
            train_X.append(x)
            train_y.append(y)
    guesses = {}
    if not test_rows:
        print("No rows need guessing.")
        return guesses
    X = np.array([[np.nan if v is None else v for v in x] for x in train_X], dtype=float)
    y = np.array(train_y, dtype=float)
    T = np.array([[np.nan if v is None else v for v in x] for _, x in test_rows], dtype=float)
    if len(y) == 0:
        fallback = 0.0
        for i, _ in test_rows:
            guesses[str(i)] = {GOAL: fallback}
    else:
        med = np.nanmedian(X, axis=0) if X.size else np.zeros(len(feat_idx))
        med = np.where(np.isnan(med), 0.0, med)
        X = np.where(np.isnan(X), med, X)
        T = np.where(np.isnan(T), med, T)
        preds = None
        if len(y) >= 5:
            try:
                from sklearn.ensemble import RandomForestRegressor
                m = RandomForestRegressor(n_estimators=300, random_state=0, min_samples_leaf=1)
                m.fit(X, y)
                preds = m.predict(T)
            except Exception:
                preds = None
        if preds is None:
            preds = np.full(len(test_rows), float(np.mean(y)))
        for (i, _), p in zip(test_rows, preds):
            guesses[str(i)] = {GOAL: float(p)}
    print(f"Estimated bill ({GOAL}) for {len(guesses)} config(s):")
    for k, v in guesses.items():
        print(f"row {k}: {v[GOAL]:.4g}")
    return guesses


def main():
    path = sys.argv[1]
    guesses = predict(path)
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
