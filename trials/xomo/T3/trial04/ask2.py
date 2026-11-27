import csv
import json
import sys

import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:]]
    return header, data


def num(v):
    try:
        if v == "?" or v == "":
            return np.nan
        return float(v)
    except ValueError:
        return np.nan


def roles(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        elif h[0].isupper():
            feats.append(i)
    return feats, goals


def main():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer

    path = sys.argv[1]
    header, data = load(path)
    feats, goals = roles(header)
    n = len(data)
    X = np.array([[num(r[i]) if i < len(r) else np.nan for i in feats] for r in data], float)
    Y = np.array([[num(r[i]) if i < len(r) else np.nan for i in goals] for r in data], float)

    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.isdigit() and int(a) < n]
    else:
        targets = [i for i in range(n) if np.all(np.isnan(Y[i]))]
    tset = set(targets)
    train = [i for i in range(n) if i not in tset]

    # keep only feature columns with some data in training
    keep = [j for j in range(X.shape[1]) if train and not np.all(np.isnan(X[train, j]))]
    X = X[:, keep]

    guesses = {}
    preds = {i: {} for i in targets}
    if targets:
        imp = SimpleImputer(strategy="median")
        if train and keep:
            imp.fit(X[train])
            Xt = imp.transform(X)
        else:
            Xt = np.zeros((n, 1))
        for k, g in enumerate(goals):
            name = header[g]
            idx = [i for i in train if not np.isnan(Y[i, k])]
            for t in targets:
                if idx:
                    pass
            if len(idx) >= 2:
                m = RandomForestRegressor(n_estimators=300, random_state=0, min_samples_leaf=1, n_jobs=-1)
                m.fit(Xt[idx], Y[idx, k])
                p = m.predict(Xt[targets])
            elif idx:
                p = np.full(len(targets), Y[idx, k].mean())
            else:
                p = np.zeros(len(targets))
            for t, v in zip(targets, p):
                preds[t][name] = float(v)
    guesses = {str(t): preds[t] for t in targets}

    print("Estimates for %d unestimated plan(s) (lower is better):" % len(targets))
    for t in targets:
        print("row %d: " % t + ", ".join("%s=%.2f" % (k, v) for k, v in preds[t].items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
