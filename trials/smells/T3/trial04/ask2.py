import sys
import csv
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier

GOALS = ["Is_LM+", "Is_FE+"]


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(v):
    v = v.strip()
    if v == "?" or v == "":
        return np.nan
    try:
        return float(v)
    except ValueError:
        if v.lower() == "true":
            return 1.0
        if v.lower() == "false":
            return 0.0
        return np.nan


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gidx = [header.index(g) for g in GOALS]
    fidx = [i for i, h in enumerate(header) if h not in GOALS]
    X = np.array([[to_float(r[i]) if i < len(r) else np.nan for i in fidx] for r in rows])
    Y = np.array([[to_float(r[i]) if i < len(r) else np.nan for i in gidx] for r in rows])
    X = np.nan_to_num(X, nan=-1.0)

    unknown = np.isnan(Y).all(axis=1)
    known = ~np.isnan(Y).any(axis=1)
    guesses = {}

    wanted = None
    if len(sys.argv) > 2:
        try:
            wanted = set(int(a) for a in sys.argv[2:])
        except ValueError:
            wanted = None
    targets = [i for i in range(len(rows)) if unknown[i]]
    if wanted is not None:
        targets = sorted(set(targets) | wanted)

    preds = {}
    for j, g in enumerate(GOALS):
        y = Y[known, j].astype(int)
        if len(y) == 0:
            for t in targets:
                preds.setdefault(t, {})[g] = 0
            continue
        if len(set(y)) < 2:
            p = float(y[0])
            for t in targets:
                preds.setdefault(t, {})[g] = p
            continue
        clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                     class_weight="balanced", n_jobs=-1)
        clf.fit(X[known], y)
        if targets:
            pr = clf.predict_proba(X[targets])
            classes = list(clf.classes_)
            k = classes.index(1)
            for t, p in zip(targets, pr[:, k]):
                preds.setdefault(t, {})[g] = float(p)

    for t in targets:
        guesses[str(t)] = {g: int(preds[t][g] >= 0.5) for g in GOALS}

    print("Guesses for new methods (1 = smelly): Is_LM+ = long method, Is_FE+ = feature envy")
    for t in targets:
        d = guesses[str(t)]
        lm, fe = d["Is_LM+"], d["Is_FE+"]
        if lm and fe:
            verdict = "both"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print(f"row {t}: {verdict} (LM prob {preds[t]['Is_LM+']:.2f}, FE prob {preds[t]['Is_FE+']:.2f})")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
