import sys
import json

from ask1 import load, num

import numpy as np
from sklearn.ensemble import RandomForestClassifier


GOALS = ["Is_LM+", "Is_FE+"]


def is_missing(v):
    return v is None or v.strip() == "?" or v.strip() == ""


def build(header, rows):
    goal_idx = [header.index(g) for g in GOALS if g in header]
    goal_names = [g for g in GOALS if g in header]
    feat_idx = []
    for i, h in enumerate(header):
        if h in GOALS or h.endswith("X") or h.endswith("+") or h.endswith("-"):
            continue
        if h[:1].isupper():
            feat_idx.append(i)
    X = np.array([[num(r[i]) if i < len(r) else float("nan") for i in feat_idx]
                  for r in rows], dtype=float)
    Y = np.array([[num(r[i]) if i < len(r) and not is_missing(r[i]) else float("nan")
                   for i in goal_idx] for r in rows], dtype=float)
    return X, Y, goal_names


def guess(path):
    header, rows = load(path)
    X, Y, goal_names = build(header, rows)
    n = len(rows)
    if X.shape[1] > 0:
        med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        inds = np.where(~np.isfinite(X))
        X[inds] = np.take(med, inds[1])
    unknown = [i for i in range(n) if np.all(np.isnan(Y[i]))] if Y.shape[1] else []
    guesses = {}
    for i in unknown:
        guesses[str(i)] = {}
    for j, g in enumerate(goal_names):
        known = ~np.isnan(Y[:, j])
        for i in unknown:
            known[i] = False
        yk = Y[known, j].astype(int)
        preds = {}
        if known.sum() == 0:
            for i in unknown:
                preds[i] = 0
        elif len(set(yk.tolist())) < 2:
            for i in unknown:
                preds[i] = int(yk[0])
        else:
            clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                         class_weight="balanced", n_jobs=1)
            clf.fit(X[known], yk)
            if unknown:
                p = clf.predict_proba(X[unknown])
                pos = list(clf.classes_).index(1)
                for k, i in enumerate(unknown):
                    preds[i] = 1 if p[k, pos] >= 0.5 else 0
        for i in unknown:
            guesses[str(i)][g] = preds[i]
    return guesses


def main():
    guesses = guess(sys.argv[1])
    for r, d in guesses.items():
        lm = d.get("Is_LM+", 0)
        fe = d.get("Is_FE+", 0)
        if lm and fe:
            verdict = "both long method and feature envy"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print(f"row {r}: guess {verdict}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
