import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, to_num
from ask2 import GOALS, feature_names, build_matrix, has_known
from ask5 import analyze


def goal_sum(row, idx, goals):
    return sum(1.0 if to_num(row[idx[g]]) > 0 else 0.0 for g in goals)


def model_scores(header, rows, a, b):
    idx = {h: i for i, h in enumerate(header)}
    goals = [g for g in GOALS if g in idx]
    feats = feature_names(header)
    X = build_matrix(header, rows, feats)
    train = [i for i, r in enumerate(rows)
             if i not in (a, b) and has_known(r, idx, goals)]
    importances = None
    if len(train) >= 5:
        y = np.array([goal_sum(rows[i], idx, goals) for i in train])
        if len(set(y.tolist())) > 1:
            m = RandomForestRegressor(n_estimators=300, random_state=0,
                                      min_samples_leaf=2, n_jobs=-1)
            m.fit(X[train], y)
            p = m.predict(X[[a, b]])
            importances = dict(zip(feats, m.feature_importances_))
            return float(p[0]), float(p[1]), importances
    loc = feats.index("LOC_method") if "LOC_method" in feats else None
    if loc is not None:
        return float(X[a, loc]), float(X[b, loc]), importances
    return 0.0, 0.0, importances


def explain(header, rows, a, b):
    idx = {h: i for i, h in enumerate(header)}
    goals = [g for g in GOALS if g in idx]
    sa, sb, imp = model_scores(header, rows, a, b)
    if has_known(rows[a], idx, goals) and has_known(rows[b], idx, goals):
        ka, kb = goal_sum(rows[a], idx, goals), goal_sum(rows[b], idx, goals)
        if ka != kb:
            sa, sb = ka, kb
    better = "a" if sa >= sb else "b"

    def val(r, c):
        return r[idx[c]] if idx[c] < len(r) else "?"

    cols = []
    res = analyze(header, rows)
    if res:
        for t in res[0]:
            f = t[1]
            if val(rows[a], f) != val(rows[b], f) and f not in cols:
                cols.append(f)
            if len(cols) >= 5:
                break
    if len(cols) < 3 and imp:
        for f, _ in sorted(imp.items(), key=lambda kv: -kv[1]):
            if f not in cols and val(rows[a], f) != val(rows[b], f):
                cols.append(f)
            if len(cols) >= 5:
                break
    reasons = [{"column": c, "a": val(rows[a], c), "b": val(rows[b], c)} for c in cols]
    return better, reasons, sa, sb


def main():
    path = sys.argv[1]
    header, rows = load(path)
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons, sa, sb = explain(header, rows, a, b)
    print(f"Row {a} (a) vs row {b} (b): row {better} is the smellier method "
          f"(scores a={sa:.3f}, b={sb:.3f}).")
    print("What differs, in terms the author can act on:")
    for r in reasons:
        print(f"  {r['column']}: a={r['a']}, b={r['b']}")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
