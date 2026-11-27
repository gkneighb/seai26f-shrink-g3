import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, to_num


def build(path):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    feats = []
    for i, h in enumerate(header):
        if i in goals or h.endswith("X") or h == "DATA":
            continue
        if h[0].isupper():
            feats.append(i)
    return header, rows, goals, feats


def guess(path):
    header, rows, goals, feats = build(path)

    def fvec(r):
        return [to_num(r[i]) if i < len(r) else None for i in feats]

    def gvec(r):
        return [to_num(r[i]) if i < len(r) else None for i in goals]

    train, test = [], []
    for n, r in enumerate(rows):
        g = gvec(r)
        if all(v is None for v in g):
            test.append(n)
        elif all(v is not None for v in g):
            train.append(n)
    if not test:
        return header, goals, {}
    X = np.array([[np.nan if v is None else v for v in fvec(rows[n])] for n in train], dtype=float)
    Y = np.array([gvec(rows[n]) for n in train], dtype=float)
    Xt = np.array([[np.nan if v is None else v for v in fvec(rows[n])] for n in test], dtype=float)
    med = np.nanmedian(X, axis=0) if len(X) else np.zeros(len(feats))
    med = np.where(np.isnan(med), 0, med)
    X = np.where(np.isnan(X), med, X)
    Xt = np.where(np.isnan(Xt), med, Xt)
    out = {}
    if len(X) == 0:
        for n in test:
            out[n] = {header[i]: 0.0 for i in goals}
        return header, goals, out
    preds = np.zeros((len(test), len(goals)))
    for k in range(len(goals)):
        m = RandomForestRegressor(n_estimators=200, random_state=1, n_jobs=1)
        m.fit(X, Y[:, k])
        preds[:, k] = m.predict(Xt)
    for j, n in enumerate(test):
        out[n] = {header[i]: float(preds[j, k]) for k, i in enumerate(goals)}
    return header, goals, out


def main():
    path = sys.argv[1]
    header, goals, out = guess(path)
    print("Guessed effort, months, defects and risk for plans not yet costed")
    print("(random forest trained on rows with known goals):")
    for n, g in out.items():
        print(f"row {n}: " + ", ".join(f"{k}={v:.2f}" for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": {str(n): g for n, g in out.items()}}))


if __name__ == "__main__":
    main()
