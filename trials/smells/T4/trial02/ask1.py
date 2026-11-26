import csv
import json
import sys

import numpy as np


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_num(v):
    try:
        return float(v)
    except ValueError:
        return float("nan")


def analyse(path, subset=None):
    header, rows = load(path)
    goal_idx = [i for i, h in enumerate(header) if h in ("Is_LM+", "Is_FE+")]
    feat_idx = [i for i, h in enumerate(header)
                if i not in goal_idx and h[:1].isupper() and not h.endswith("X")]
    X = np.array([[to_num(r[i]) if i < len(r) else float("nan") for i in feat_idx]
                  for r in rows])
    X = np.nan_to_num(X, nan=0.0)
    G = np.array([[to_num(r[i]) if i < len(r) else float("nan") for i in goal_idx]
                  for r in rows])
    G = np.nan_to_num(G, nan=0.0)
    goal_sum = G.sum(axis=1)

    pred = np.zeros(len(rows))
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_predict
        y = (goal_sum > 0).astype(int)
        if y.sum() >= 5 and (1 - y).sum() >= 5:
            clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
            pred = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
    except Exception:
        pass

    score = goal_sum + 0.5 * pred
    cand = list(range(len(rows))) if not subset else [i for i in subset if 0 <= i < len(rows)]
    cand.sort(key=lambda i: -score[i])
    top = cand[:5]

    print("Smelliest methods (Is_LM+ = long method, Is_FE+ = feature envy), best first:")
    for i in top:
        print(f"row {i}: Is_LM+={G[i][0]:.0f} Is_FE+={G[i][1]:.0f} "
              f"model_score={pred[i]:.2f}")
    return top


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = [int(a) for a in sys.argv[2:]]
        except ValueError:
            subset = None
    top = analyse(sys.argv[1], subset)
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
