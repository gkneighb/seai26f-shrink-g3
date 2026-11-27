import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier

GOALS = ["Is_LM+", "Is_FE+"]


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return np.nan


def build(header, rows):
    feats = [i for i, h in enumerate(header)
             if h not in GOALS and not h.endswith("X")]
    X = np.array([[to_float(r[i]) for i in feats] for r in rows], dtype=float)
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    gi = [header.index(g) for g in GOALS if g in header]
    Y = np.array([[to_float(r[i]) for i in gi] for r in rows], dtype=float)
    Y = np.nan_to_num(Y)
    return feats, X, Y


def analyse(path, a, b):
    header, rows = load(path)
    feats, X, Y = build(header, rows)
    names = [header[i] for i in feats]

    score = np.zeros(len(rows))
    imp = np.zeros(len(feats))
    for k in range(Y.shape[1]):
        y = Y[:, k].astype(int)
        if len(set(y)) < 2:
            continue
        m = RandomForestClassifier(n_estimators=200, random_state=0,
                                   class_weight="balanced", n_jobs=1)
        m.fit(X, y)
        score += m.predict_proba(X)[:, list(m.classes_).index(1)]
        imp += m.feature_importances_

    actual = Y.sum(axis=1)
    if actual[a] != actual[b]:
        better = "a" if actual[a] > actual[b] else "b"
    else:
        better = "a" if score[a] >= score[b] else "b"

    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    diff = np.abs(X[a] - X[b]) / sd * imp
    order = [j for j in np.argsort(-diff) if diff[j] > 0][:5]

    print(f"Row {a}: smell labels {[rows[a][header.index(g)] for g in GOALS if g in header]}, "
          f"model smell score {score[a]:.2f}")
    print(f"Row {b}: smell labels {[rows[b][header.index(g)] for g in GOALS if g in header]}, "
          f"model smell score {score[b]:.2f}")
    print(f"Row {better} is the more smelly method (higher is better for the client).")
    print("Main differences driving this (what the author can act on):")
    reasons = []
    for j in order:
        col = names[j]
        va, vb = rows[a][feats[j]], rows[b][feats[j]]
        print(f"  {col}: row a = {va}, row b = {vb}")
        reasons.append({"column": col, "a": va, "b": vb})
    return {"better": better, "reasons": reasons}


def main():
    path = sys.argv[1]
    a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    res = analyse(path, a, b)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
