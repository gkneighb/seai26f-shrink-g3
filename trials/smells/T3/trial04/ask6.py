import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return float("nan")


def analyse(path, a, b):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if not h.endswith("+") and not h.endswith("-") and not h.endswith("X")]
    X = np.array([[to_float(r[i]) for i in feats] for r in rows])
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    Y = np.array([[to_float(r[i]) for i in goals] for r in rows])
    Y = np.nan_to_num(Y)

    imp = np.zeros(len(feats))
    prob = np.zeros(len(rows))
    for k in range(len(goals)):
        y = (Y[:, k] > 0).astype(int)
        if len(set(y)) < 2:
            continue
        m = RandomForestClassifier(n_estimators=200, random_state=0, class_weight="balanced")
        m.fit(X, y)
        imp += m.feature_importances_
        prob += m.predict_proba(X)[:, 1 if m.classes_[-1] == 1 else 0]

    sa, sb = Y[a].sum(), Y[b].sum()
    if sa != sb:
        better = "a" if sa > sb else "b"
    else:
        better = "a" if prob[a] >= prob[b] else "b"

    sd = X.std(axis=0)
    sd[sd == 0] = 1
    diff = np.abs(X[a] - X[b]) / sd
    contrib = imp * diff
    order = [j for j in np.argsort(-contrib) if X[a][j] != X[b][j]][:4]

    print(f"Row {a} goals: " + ", ".join(f"{header[g]}={rows[a][g]}" for g in goals))
    print(f"Row {b} goals: " + ", ".join(f"{header[g]}={rows[b][g]}" for g in goals))
    print(f"Row {better == 'a' and a or b} is the better (more smelly) method for the client's purpose.")
    print("Metrics that most separate the two methods (weighted by model importance):")
    reasons = []
    for j in order:
        c = feats[j]
        print(f"  {header[c]}: row {a} = {rows[a][c]}, row {b} = {rows[b][c]}")
        reasons.append({"column": header[c], "a": rows[a][c], "b": rows[b][c]})
    print("Author action: reduce the metrics above in the flagged method "
          "(split long/complex logic, cut foreign-data access and coupling).")
    return {"better": better, "reasons": reasons}


def main():
    path = sys.argv[1]
    a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    result = analyse(path, a, b)
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
