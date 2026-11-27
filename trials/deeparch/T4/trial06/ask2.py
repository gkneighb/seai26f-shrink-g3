import json
import sys

import numpy as np

from ask1 import load, to_float


def build(path):
    header, rows = load(path)
    goal_idx = header.index("Aws-theano-")
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat = [j for j in range(len(header)) if j != goal_idx and j not in ignore]
    X, y, idx_train, X_miss, idx_miss = [], [], [], [], []
    for i, r in enumerate(rows):
        g = to_float(r[goal_idx]) if goal_idx < len(r) else None
        x = [to_float(r[j]) if j < len(r) else None for j in feat]
        if g is None:
            X_miss.append(x)
            idx_miss.append(i)
        else:
            X.append(x)
            y.append(g)
            idx_train.append(i)
    return header, feat, X, y, X_miss, idx_miss


def fill(X, med):
    return np.array([[med[j] if v is None else v for j, v in enumerate(r)]
                     for r in X], dtype=float)


def guess(path):
    header, feat, X, y, Xm, idx_miss = build(path)
    goal = "Aws-theano-"
    out = {}
    if not idx_miss:
        print("No rows need guessing.")
        print("RESULT " + json.dumps({"guesses": out}))
        return
    nf = len(feat)
    med = []
    for j in range(nf):
        col = [r[j] for r in X if r[j] is not None]
        med.append(float(np.median(col)) if col else 0.0)
    if len(y) == 0:
        for i in idx_miss:
            out[str(i)] = {goal: 0.0}
    else:
        ya = np.array(y, dtype=float)
        if len(y) >= 5:
            from sklearn.ensemble import RandomForestRegressor
            model = RandomForestRegressor(n_estimators=300, random_state=0,
                                          min_samples_leaf=1)
            model.fit(fill(X, med), ya)
            preds = model.predict(fill(Xm, med))
        else:
            preds = [float(np.mean(ya))] * len(idx_miss)
        for i, p in zip(idx_miss, preds):
            out[str(i)] = {goal: float(p)}
    print(f"Estimated training bill for {len(idx_miss)} config(s) "
          f"(random forest on {len(y)} known runs):")
    for i in idx_miss:
        print(f"  row {i}: {out[str(i)][goal]:.4g}")
    print("RESULT " + json.dumps({"guesses": out}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    guess(sys.argv[1])


if __name__ == "__main__":
    main()
