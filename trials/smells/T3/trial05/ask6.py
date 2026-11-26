import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return np.nan
    low = s.lower()
    if low == "true":
        return 1.0
    if low == "false":
        return 0.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def analyse(path, a, b):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if not h.endswith("+") and not h.endswith("-")
             and not h.endswith("X") and h[:1].isupper()]
    X = np.array([[to_num(r[i]) for i in feats] for r in rows], dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    Y = np.array([[to_num(r[i]) for i in goals] for r in rows], dtype=float)
    Y = np.nan_to_num(Y)

    model = RandomForestRegressor(n_estimators=200, random_state=0,
                                  min_samples_leaf=2, n_jobs=-1)
    model.fit(X, Y)
    pred = model.predict(X[[a, b]]).sum(axis=1)
    actual = Y[[a, b]].sum(axis=1)

    if actual[0] != actual[1]:
        better = "a" if actual[0] > actual[1] else "b"
    else:
        better = "a" if pred[0] >= pred[1] else "b"

    imp = model.feature_importances_
    sd = X.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    score = imp * np.abs(X[a] - X[b]) / sd
    order = np.argsort(-score)
    top = [k for k in order if score[k] > 0][:5]

    print("Row a (%d): goals %s, model score %.3f" %
          (a, {header[g]: rows[a][g] for g in goals}, pred[0]))
    print("Row b (%d): goals %s, model score %.3f" %
          (b, {header[g]: rows[b][g] for g in goals}, pred[1]))
    print("Row %s is more smelly (better for finding smelly methods)." % better)
    print("Main differing metrics (weighted by model importance):")
    reasons = []
    for k in top:
        col = feats[k]
        print("  %s: a=%s b=%s (importance %.3f)" %
              (header[col], rows[a][col], rows[b][col], imp[k]))
        reasons.append({"column": header[col], "a": rows[a][col],
                        "b": rows[b][col]})
    print("To act: reduce the metrics above (size, complexity, foreign data "
          "access, coupling) in the flagged method.")
    return {"better": better, "reasons": reasons}


def main():
    path = sys.argv[1]
    a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    result = analyse(path, a, b)
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
