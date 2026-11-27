import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ask1 import load, to_num

GOALS = ("Is_LM+", "Is_FE+")


def build(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [g for g in GOALS if g in idx]
    feats = [h for h in header
             if h not in goals and h[:1].isupper() and not h.endswith("X")]

    def cell(r, h):
        i = idx[h]
        return to_num(r[i]) if i < len(r) else None

    X = np.array([[np.nan if cell(r, h) is None else cell(r, h) for h in feats]
                  for r in rows], dtype=float).reshape(len(rows), len(feats))
    Y = {g: [cell(r, g) for r in rows] for g in goals}
    return goals, feats, X, Y


def impute(X, ref):
    med = np.nanmedian(ref, axis=0) if len(ref) else np.zeros(X.shape[1])
    med = np.where(np.isnan(med), 0, med)
    X = X.copy()
    inds = np.where(np.isnan(X))
    X[inds] = np.take(med, inds[1])
    return X


def guess(header, rows, targets=None):
    goals, feats, X, Y = build(header, rows)
    if targets is None:
        targets = [i for i in range(len(rows))
                   if all(Y[g][i] is None for g in goals)]
    tset = set(targets)
    out = {str(i): {} for i in targets}
    if not targets:
        return out
    for g in goals:
        train = [i for i in range(len(rows)) if i not in tset and Y[g][i] is not None]
        if not train or not feats:
            for i in targets:
                out[str(i)][g] = 0
            continue
        Xt = X[train]
        yt = np.array([int(Y[g][i] > 0) for i in train])
        Xtr = impute(Xt, Xt)
        Xte = impute(X[targets], Xt)
        if len(set(yt.tolist())) < 2:
            preds = [int(yt[0])] * len(targets)
        else:
            clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1,
                                         min_samples_leaf=2)
            clf.fit(Xtr, yt)
            p = clf.predict_proba(Xte)[:, 1]
            preds = [int(v >= 0.5) for v in p]
        for i, v in zip(targets, preds):
            out[str(i)][g] = v
    return out


def main():
    path = sys.argv[1]
    header, rows = load(path)
    targets = None
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.strip().lstrip("-").isdigit()]
        targets = [t for t in targets if 0 <= t < len(rows)]
    guesses = guess(header, rows, targets)
    for k, v in guesses.items():
        lm = v.get("Is_LM+", 0)
        fe = v.get("Is_FE+", 0)
        if lm and fe:
            verdict = "both long method and feature envy"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print("row %s: guess = %s" % (k, verdict))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
