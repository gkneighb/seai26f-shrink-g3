import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    return header, rows


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def main():
    path = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    X = np.array([[to_num(r[i]) if i < len(r) else np.nan for i in feats] for r in rows])
    Y = np.array([[to_num(r[i]) if i < len(r) else np.nan for i in goals] for r in rows])
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    Xi = np.where(np.isnan(X), med, X)

    score = np.nansum(Y, axis=1)
    ok = ~np.all(np.isnan(Y), axis=1)
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    model.fit(Xi[ok], score[ok])
    pred = model.predict(Xi)
    imp = model.feature_importances_

    sa, sb = score[ia], score[ib]
    if sa != sb:
        better = "a" if sa > sb else "b"
        basis = "actual smell labels"
    else:
        better = "a" if pred[ia] >= pred[ib] else "b"
        basis = "model-predicted smell score (labels tie)"

    print("Row a (%d): goals %s, predicted score %.3f" % (
        ia, {header[g]: rows[ia][g] for g in goals}, pred[ia]))
    print("Row b (%d): goals %s, predicted score %.3f" % (
        ib, {header[g]: rows[ib][g] for g in goals}, pred[ib]))
    print("Row %s is more smelly (better for finding smells), based on %s." % (better, basis))

    order = np.argsort(-imp)
    reasons = []
    for k in order:
        i = feats[k]
        va, vb = rows[ia][i], rows[ib][i]
        if va.strip() == vb.strip():
            continue
        reasons.append({"column": header[i], "a": va, "b": vb})
        if len(reasons) == 5:
            break
    print("Most influential differing properties (by model importance):")
    for r in reasons:
        print("  %s: a=%s, b=%s" % (r["column"], r["a"], r["b"]))
    print("To act: reduce size, complexity, and foreign-data access in the flagged method "
          "(e.g. LOC, CYCLO, nesting, ATFD/FDP) by extracting or moving code.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
