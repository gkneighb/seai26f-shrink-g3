import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r and any(c.strip() for c in r)]
    return header, data


def tofloat(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def build(header, data):
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    feats = []
    for i, h in enumerate(header):
        if i in goals or h[-1] == "X":
            continue
        vals = [r[i] for r in data if i < len(r) and r[i] != "?"]
        if vals and all(tofloat(v) is not None for v in vals):
            feats.append(i)
    return goals, feats


def matrix(data, feats):
    X = np.full((len(data), len(feats)), np.nan)
    for a, r in enumerate(data):
        for b, i in enumerate(feats):
            v = tofloat(r[i]) if i < len(r) else None
            if v is not None:
                X[a, b] = v
    return X


def main():
    path = sys.argv[1]
    header, data = load(path)
    goals, feats = build(header, data)

    def gval(r, g):
        return tofloat(r[g]) if g < len(r) else None

    if len(sys.argv) > 2:
        targets = [int(x) for x in sys.argv[2:] if x.lstrip("-").isdigit()]
    else:
        targets = [k for k, r in enumerate(data)
                   if all(gval(r, g) is None for g in goals)]
    tset = set(targets)

    X = matrix(data, feats)
    med = np.nanmedian(X, axis=0) if len(data) else np.zeros(len(feats))
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])

    guesses = {}
    for k in targets:
        guesses[str(k)] = {}
    for g in goals:
        name = header[g]
        train = [k for k, r in enumerate(data)
                 if k not in tset and gval(r, g) is not None]
        if not targets:
            continue
        if len(train) == 0:
            preds = [0.0] * len(targets)
        elif len(train) < 3:
            m = float(np.mean([gval(data[k], g) for k in train]))
            preds = [m] * len(targets)
        else:
            y = np.array([gval(data[k], g) for k in train])
            model = RandomForestRegressor(n_estimators=300, random_state=1,
                                          min_samples_leaf=1, n_jobs=1)
            model.fit(X[train], y)
            preds = model.predict(X[targets])
        for k, p in zip(targets, preds):
            guesses[str(k)][name] = round(float(p), 4)

    print("Estimated outcomes for %d uncosted plan(s) (lower is better):" % len(targets))
    for k in targets:
        print("row %d: " % k + ", ".join("%s=%s" % (n, v) for n, v in guesses[str(k)].items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
