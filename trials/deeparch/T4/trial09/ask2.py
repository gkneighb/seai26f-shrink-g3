import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load

GOAL = "Aws-theano-"


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def build_features(header, rows, goal_idx):
    cols = [j for j, h in enumerate(header) if j != goal_idx and not h.endswith("X")]
    cats = {}
    X = np.full((len(rows), len(cols)), np.nan)
    for ci, j in enumerate(cols):
        for i, r in enumerate(rows):
            raw = r[j].strip() if j < len(r) else "?"
            if raw in ("?", ""):
                continue
            v = to_float(raw)
            if v is None:
                d = cats.setdefault(j, {})
                v = float(d.setdefault(raw, len(d)))
            X[i, ci] = v
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0) if len(rows) else np.zeros(len(cols))
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    return X


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal_idx = header.index(GOAL)
    y = []
    for r in rows:
        y.append(to_float(r[goal_idx]) if len(r) > goal_idx else None)
    X = build_features(header, rows, goal_idx)

    missing = [i for i, v in enumerate(y) if v is None]
    if len(sys.argv) > 2:
        try:
            targets = [int(a) for a in sys.argv[2:] if 0 <= int(a) < len(rows)]
        except ValueError:
            targets = missing
    else:
        targets = missing

    train = [i for i, v in enumerate(y) if v is not None]
    guesses = {}
    if targets:
        if len(train) >= 3:
            model = RandomForestRegressor(n_estimators=300, random_state=0)
            model.fit(X[train], np.array([y[i] for i in train]))
            preds = model.predict(X[targets])
        elif train:
            m = float(np.mean([y[i] for i in train]))
            preds = [m] * len(targets)
        else:
            preds = [0.0] * len(targets)
        for i, p in zip(targets, preds):
            guesses[str(i)] = {GOAL: float(p)}

    print("Guessed training bill for configs not yet run:")
    for k, v in guesses.items():
        print(f"row {k}: predicted bill = {v[GOAL]:.4f}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
