import sys
import csv
import json

import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def is_goal(n):
    return n[-1] in "+-"


def is_ignored(n):
    return n[-1] == "X"


def is_num(n):
    return n[0].isupper()


def to_float(v):
    if v == "?" or v == "":
        return np.nan
    try:
        return float(v)
    except ValueError:
        return np.nan


def build_features(header, data):
    cols = [i for i, n in enumerate(header) if not is_goal(n) and not is_ignored(n)]
    blocks = []
    for i in cols:
        vals = [r[i] if i < len(r) else "?" for r in data]
        if is_num(header[i]):
            x = np.array([to_float(v) for v in vals])
            med = np.nanmedian(x) if np.any(~np.isnan(x)) else 0.0
            x = np.where(np.isnan(x), med, x)
            blocks.append(x.reshape(-1, 1))
        else:
            cats = sorted(set(v for v in vals if v != "?"))
            for c in cats:
                blocks.append(np.array([1.0 if v == c else 0.0 for v in vals]).reshape(-1, 1))
    if not blocks:
        return np.zeros((len(data), 1))
    return np.hstack(blocks)


def main():
    from sklearn.ensemble import RandomForestRegressor

    path = sys.argv[1]
    header, data = load(path)
    goals = [i for i, n in enumerate(header) if is_goal(n)]
    G = np.array([[to_float(r[i]) if i < len(r) else np.nan for i in goals] for r in data])
    X = build_features(header, data)

    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    else:
        targets = [k for k in range(len(data)) if np.all(np.isnan(G[k]))]
    tset = set(targets)

    guesses = {}
    preds = {k: {} for k in targets}
    for j, gi in enumerate(goals):
        train = [k for k in range(len(data)) if k not in tset and not np.isnan(G[k, j])]
        name = header[gi]
        if not targets:
            continue
        if len(train) >= 5:
            model = RandomForestRegressor(n_estimators=200, random_state=1, min_samples_leaf=2)
            model.fit(X[train], G[train, j])
            p = model.predict(X[targets])
        elif train:
            p = np.full(len(targets), float(np.mean(G[train, j])))
        else:
            p = np.zeros(len(targets))
        for t, v in zip(targets, p):
            preds[t][name] = float(v)

    print("Estimated EFFORT, MONTHS, DEFECTS, RISKS for uncosted plans "
          "(random forest trained on already-costed rows):")
    for k in targets:
        print(f"row {k}: " + ", ".join(f"{n}={v:.2f}" for n, v in preds[k].items()))
    guesses = {str(k): preds[k] for k in targets}
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
