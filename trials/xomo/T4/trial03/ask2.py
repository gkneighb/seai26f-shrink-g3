import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, goal_indices, to_float


def feature_indices(header, gi):
    skip = set(gi)
    out = []
    for i, h in enumerate(header):
        if i in skip or h.endswith("X"):
            continue
        out.append(i)
    return out


def build_features(header, rows, fi):
    cols = []
    for i in fi:
        numeric = header[i][:1].isupper()
        raw = [r[i].strip() if i < len(r) else "?" for r in rows]
        if numeric:
            vals = [to_float(s) for s in raw]
        else:
            cats = {}
            vals = []
            for s in raw:
                if s == "?" or s == "":
                    vals.append(None)
                else:
                    vals.append(float(cats.setdefault(s, len(cats))))
        known = [v for v in vals if v is not None]
        med = float(np.median(known)) if known else 0.0
        cols.append([med if v is None else v for v in vals])
    return np.array(cols, dtype=float).T if cols else np.zeros((len(rows), 0))


def predict(header, rows, extra=()):
    gi = goal_indices(header)
    fi = feature_indices(header, gi)
    X = build_features(header, rows, fi)
    goals = []
    for r in rows:
        goals.append([to_float(r[i]) if i < len(r) else None for i in gi])
    targets = [n for n, g in enumerate(goals) if all(v is None for v in g)]
    for n in extra:
        if 0 <= n < len(rows) and n not in targets:
            targets.append(n)
    tset = set(targets)
    train = [n for n, g in enumerate(goals)
             if n not in tset and all(v is not None for v in g)]
    guesses = {}
    if not targets:
        return guesses
    if not train:
        for n in targets:
            guesses[str(n)] = {header[i]: 0.0 for i in gi}
        return guesses
    Y = np.array([goals[n] for n in train], dtype=float)
    model = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=1)
    model.fit(X[train], Y)
    P = model.predict(X[targets])
    for n, p in zip(targets, P):
        guesses[str(n)] = {header[i]: float(round(p[k], 4)) for k, i in enumerate(gi)}
    return guesses


def main():
    path = sys.argv[1]
    header, rows = load(path)
    extra = []
    for a in sys.argv[2:]:
        for p in a.replace(",", " ").split():
            try:
                extra.append(int(p))
            except ValueError:
                pass
    guesses = predict(header, rows, extra)
    print("Guessed goals for uncosted plans (random-forest trained on costed plans):")
    for n, g in guesses.items():
        print(f"row {n}: " + ", ".join(f"{k}={v:g}" for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
