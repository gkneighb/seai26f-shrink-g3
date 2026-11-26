import sys
import json

import numpy as np

from ask1 import load

GOAL = "Aws-theano-"


def is_missing(v):
    v = v.strip()
    return v == "" or v == "?"


def goal_value(r, gi):
    if gi >= len(r) or is_missing(r[gi]):
        return None
    try:
        return float(r[gi])
    except ValueError:
        return None


def build_features(header, rows, gi):
    cols = [j for j, h in enumerate(header)
            if j != gi and not h.endswith("X") and not h.endswith("+") and not h.endswith("-")]
    mats = []
    for j in cols:
        raw = [(r[j].strip() if j < len(r) else "?") for r in rows]
        present = [v for v in raw if not is_missing(v)]
        numeric = True
        for v in present:
            try:
                float(v)
            except ValueError:
                numeric = False
                break
        if numeric:
            vals = [float(v) for v in present]
            med = float(np.median(vals)) if vals else 0.0
            mats.append(np.array([med if is_missing(v) else float(v) for v in raw]).reshape(-1, 1))
        else:
            cats = sorted(set(present))
            m = np.zeros((len(raw), len(cats) + 1))
            for i, v in enumerate(raw):
                if is_missing(v):
                    m[i, len(cats)] = 1
                else:
                    m[i, cats.index(v)] = 1
            mats.append(m)
    if not mats:
        return np.zeros((len(rows), 1))
    return np.hstack(mats)


def guess(path, subset=None):
    from sklearn.ensemble import RandomForestRegressor

    header, rows = load(path)
    gi = header.index(GOAL)
    keep = [i for i, r in enumerate(rows) if r and not all(c.strip() == "" for c in r)]
    goals = {i: goal_value(rows[i], gi) for i in keep}
    if subset:
        targets = [i for i in subset if i in goals]
    else:
        targets = [i for i in keep if goals[i] is None]
    tset = set(targets)
    train = [i for i in keep if goals[i] is not None and i not in tset]
    guesses = {}
    if not targets:
        print("No rows to guess.")
        return guesses
    if not train:
        print("No training data; cannot guess.")
        return guesses

    X = build_features(header, rows, gi)
    y = np.array([goals[i] for i in train])
    use_log = bool(np.all(y > 0))
    yt = np.log(y) if use_log else y
    model = RandomForestRegressor(n_estimators=300, random_state=0, min_samples_leaf=1)
    model.fit(X[train], yt)
    pred = model.predict(X[targets])
    if use_log:
        pred = np.exp(pred)
    for i, p in zip(targets, pred):
        guesses[str(i)] = {GOAL: float(p)}
        print(f"Row {i}: expected bill about {p:.4g}")
    return guesses


def main(path, subset=None):
    g = guess(path, subset)
    print("RESULT " + json.dumps({"guesses": g}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    sub = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(sys.argv[1], sub)
