import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load

GOAL = "Aws-theano-"


def to_float(s):
    try:
        x = float(s.strip())
    except (ValueError, AttributeError):
        return None
    if x != x:
        return None
    return x


def is_ignored(name):
    return name.endswith("X")


def build_features(header, rows, feat_idx):
    n = len(rows)
    cols = []
    for j in feat_idx:
        raw = [(r[j].strip() if j < len(r) else "?") for r in rows]
        # numeric view (if parseable) for ordering information
        nums = [to_float(v) if v != "?" else None for v in raw]
        good = [x for x in nums if x is not None]
        if good:
            med = float(np.median(good))
            cols.append(np.array([x if x is not None else med for x in nums], dtype=float))
        # symbol view: one-hot of the values
        cats = sorted(set(raw))
        if len(cats) <= 50:
            for c in cats:
                cols.append(np.array([1.0 if v == c else 0.0 for v in raw]))
    if not cols:
        return np.zeros((n, 1))
    return np.column_stack(cols)


def predict_rows(header, rows, targets):
    goal = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header) if j != goal and not is_ignored(h)]
    X = build_features(header, rows, feat_idx)
    y = []
    train = []
    for i, r in enumerate(rows):
        if i in targets:
            continue
        v = to_float(r[goal]) if len(r) > goal else None
        if v is None:
            continue
        train.append(i)
        y.append(v)
    out = {}
    if not train:
        for t in targets:
            out[t] = 0.0
        return out
    y = np.array(y)
    if len(train) < 3:
        for t in targets:
            out[t] = float(y.mean())
        return out
    model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1)
    model.fit(X[train], y)
    preds = model.predict(X[sorted(targets)])
    for t, p in zip(sorted(targets), preds):
        out[t] = float(p)
    return out


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal = header.index(GOAL)
    if len(sys.argv) > 2:
        targets = set()
        for a in sys.argv[2:]:
            for part in a.replace(",", " ").split():
                try:
                    k = int(part)
                except ValueError:
                    continue
                if 0 <= k < len(rows):
                    targets.add(k)
    else:
        targets = set()
        for i, r in enumerate(rows):
            if len(r) <= goal or to_float(r[goal]) is None:
                targets.add(i)
    preds = predict_rows(header, rows, targets)
    print("Guessed training bill for the configs to be launched:")
    guesses = {}
    for t in sorted(preds):
        guesses[str(t)] = {GOAL: preds[t]}
        print("row %d: estimated bill %.4f" % (t, preds[t]))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
