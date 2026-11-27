import sys
import json

import numpy as np

from ask1 import load, to_num
from ask2 import GOALS, feature_names, build_matrix

KEY = ["LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
       "MAXNESTING_method", "CFNAMM_method", "NOLV_method", "FANOUT_method",
       "CINT_method"]


def heuristic(header, rows):
    feats = feature_names(header)
    X = build_matrix(header, rows, feats)
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    cols = [feats.index(k) for k in KEY if k in feats]
    h = Z[:, cols].sum(1) if cols else Z.sum(1)
    return X, Z, h


def goal_val(row, idx, goals):
    return sum(1.0 if to_num(row[idx[g]]) > 0 else 0.0
               for g in goals if idx[g] < len(row))


def choose(header, rows, k=12, n_label=8):
    idx = {h: i for i, h in enumerate(header)}
    goals = [g for g in GOALS if g in idx]
    n = len(rows)
    X, Z, h = heuristic(header, rows)
    order = list(np.argsort(-h))
    k = min(k, n)
    n_label = min(n_label, 12, n)
    seeds = order[:4] + [order[p] for p in (8, 16, 32, 64, 128) if p < n]
    labelled = []
    for s in seeds:
        if int(s) not in labelled and len(labelled) < n_label:
            labelled.append(int(s))
    for s in order:
        if len(labelled) >= n_label:
            break
        if int(s) not in labelled:
            labelled.append(int(s))
    y = {i: goal_val(rows[i], idx, goals) for i in labelled}
    score = h.copy()
    yb = np.array([1 if y[i] > 0 else 0 for i in labelled])
    if len(set(yb.tolist())) > 1:
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=300, random_state=0,
                                     class_weight="balanced", min_samples_leaf=1,
                                     n_jobs=-1)
        clf.fit(Z[labelled], yb)
        p = clf.predict_proba(Z)[:, list(clf.classes_).index(1)]
        rank_h = np.argsort(np.argsort(-h)) / max(1, n - 1)
        score = p + 0.5 * (1 - rank_h)
    lab_set = set(labelled)
    smelly = sorted([i for i in labelled if y[i] > 0], key=lambda i: -y[i])
    rest = [int(i) for i in np.argsort(-score) if int(i) not in lab_set]
    picks = (smelly + rest)[:k]
    if len(picks) < k:
        extra = [i for i in labelled if i not in picks]
        picks += extra[:k - len(picks)]
    return labelled, picks, y


def main():
    path = sys.argv[1]
    header, rows = load(path)
    labelled, picks, y = choose(header, rows)
    print("Twelve methods to deep-review, most likely worst offenders first:")
    for i in picks:
        tag = " (confirmed smelly)" if y.get(i, 0) > 0 else ""
        print(f"row {i}{tag}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
