import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, to_num


def feature_matrix(header, data, feats):
    cols = []
    for i in feats:
        if header[i][:1].isupper():
            vals = [to_num(r[i]) if i < len(r) else None for r in data]
        else:
            cats = {}
            vals = []
            for r in data:
                s = r[i].strip() if i < len(r) else "?"
                if s in ("?", ""):
                    vals.append(None)
                else:
                    vals.append(float(cats.setdefault(s, len(cats))))
        known = [v for v in vals if v is not None]
        med = float(np.median(known)) if known else 0.0
        cols.append([med if v is None else v for v in vals])
    if not cols:
        return np.zeros((len(data), 1))
    return np.array(cols, dtype=float).T


def guess(path, subset=None):
    header, data = load(path)
    goals = [i for i, h in enumerate(header)
             if (h.endswith("-") or h.endswith("+")) and not h.endswith("X")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X")]
    X = feature_matrix(header, data, feats)
    train, test = [], []
    Y = {}
    for n, r in enumerate(data):
        vals = [to_num(r[i]) if i < len(r) else None for i in goals]
        if all(v is None for v in vals):
            if subset is None or n in subset:
                test.append(n)
        elif all(v is not None for v in vals):
            train.append(n)
            Y[n] = vals
    out = {}
    if not test:
        return header, goals, out
    if train:
        model = RandomForestRegressor(n_estimators=300, random_state=1, min_samples_leaf=2)
        yt = np.array([Y[n] for n in train])
        model.fit(X[train], yt)
        pred = model.predict(X[test])
    else:
        pred = np.zeros((len(test), len(goals)))
    for k, n in enumerate(test):
        out[str(n)] = {header[i]: round(float(pred[k][j]), 4) for j, i in enumerate(goals)}
    return header, goals, out


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(a.strip(",[]")) for a in sys.argv[2:] if a.strip(",[]"))
        except ValueError:
            subset = None
    header, goals, out = guess(path, subset)
    print("Guessed goals for uncosted plans (random forest trained on costed rows):")
    for n, g in out.items():
        print(f"row {n}: " + ", ".join(f"{k}={v:g}" for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": out}))


if __name__ == "__main__":
    main()
