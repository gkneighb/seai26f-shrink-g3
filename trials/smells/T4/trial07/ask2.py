import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ask1 import load, to_num

GOALS = ["Is_LM+", "Is_FE+"]


def feature_names(header):
    return [h for h in header
            if h not in GOALS and h[:1].isupper() and not h.endswith("X")]


def build_matrix(header, rows, feats):
    idx = {h: i for i, h in enumerate(header)}
    return np.array([[to_num(r[idx[h]]) if idx[h] < len(r) else 0.0 for h in feats]
                     for r in rows], dtype=float).reshape(len(rows), len(feats))


def is_unknown(row, idx, goals):
    return all(idx[g] >= len(row) or row[idx[g]].strip() == "?" for g in goals)


def has_known(row, idx, goals):
    return all(idx[g] < len(row) and row[idx[g]].strip() not in ("?", "") for g in goals)


def guess(header, rows, targets):
    idx = {h: i for i, h in enumerate(header)}
    goals = [g for g in GOALS if g in idx]
    feats = feature_names(header)
    X = build_matrix(header, rows, feats)
    tset = set(targets)
    train = [i for i, r in enumerate(rows) if i not in tset and has_known(r, idx, goals)]
    result = {str(t): {} for t in targets}
    if not targets:
        return result
    for g in goals:
        if train:
            y = np.array([1 if to_num(rows[i][idx[g]]) > 0 else 0 for i in train])
        else:
            y = np.array([])
        if len(set(y.tolist())) < 2:
            val = float(y[0]) if len(y) else 0.0
            for t in targets:
                result[str(t)][g] = val
            continue
        clf = RandomForestClassifier(n_estimators=300, random_state=0,
                                     class_weight="balanced",
                                     min_samples_leaf=2, n_jobs=-1)
        clf.fit(X[train], y)
        p = clf.predict_proba(X[targets])[:, list(clf.classes_).index(1)]
        for t, pi in zip(targets, p):
            result[str(t)][g] = 1 if pi >= 0.5 else 0
    return result


def main():
    path = sys.argv[1]
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    goals = [g for g in GOALS if g in idx]
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        targets = [t for t in targets if 0 <= t < len(rows)]
    else:
        targets = [i for i, r in enumerate(rows) if is_unknown(r, idx, goals)]
    res = guess(header, rows, targets)
    for t in targets:
        g = res[str(t)]
        lm = g.get("Is_LM+", 0)
        fe = g.get("Is_FE+", 0)
        if lm and fe:
            verdict = "both long method and feature envy"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither smell"
        print(f"row {t}: {verdict} (Is_LM+={lm}, Is_FE+={fe})")
    print("RESULT " + json.dumps({"guesses": res}))


if __name__ == "__main__":
    main()
