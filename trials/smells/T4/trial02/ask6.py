import json
import sys

import numpy as np

from ask1 import load
from ask2 import build


def explain(path, a, b):
    from sklearn.ensemble import RandomForestClassifier
    header, rows = load(path)
    _, goal_idx, X, G = build(path)
    feat_idx = [i for i, h in enumerate(header)
                if i not in goal_idx and h[:1].isupper() and not h.endswith("X")]
    feat = [header[i] for i in feat_idx]

    known = ~np.all(np.isnan(G), axis=1)
    y = (np.nansum(G, axis=1) > 0).astype(int)
    prob = {a: 0.0, b: 0.0}
    imp = np.ones(len(feat)) / max(len(feat), 1)
    if known.sum() > 0 and len(set(y[known])) > 1:
        rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1,
                                    class_weight="balanced", min_samples_leaf=2)
        rf.fit(X[known], y[known])
        imp = rf.feature_importances_
        p = rf.predict_proba(X[[a, b]])[:, 1]
        prob = {a: float(p[0]), b: float(p[1])}

    def score(i):
        if known[i]:
            return float(np.nansum(G[i])) + 0.5 * prob[i]
        return prob[i]

    sa, sb = score(a), score(b)
    better = "a" if sa >= sb else "b"
    win, lose = (a, b) if better == "a" else (b, a)

    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    diff = (X[win] - X[lose]) / sd
    weight = imp * np.abs(diff)
    order = [j for j in np.argsort(-weight) if weight[j] > 0][:5]

    def raw(i, col):
        return rows[i][col] if col < len(rows[i]) else "?"

    print(f"Row {a}: smell score {sa:.2f} (model probability {prob[a]:.2f})")
    print(f"Row {b}: smell score {sb:.2f} (model probability {prob[b]:.2f})")
    print(f"Row {better} is the stronger smell candidate (higher is better for the client).")
    print("What drives the difference, in terms the author can act on:")
    reasons = []
    for j in order:
        col = feat_idx[j]
        va, vb = raw(a, col), raw(b, col)
        hi = "higher" if diff[j] > 0 else "lower"
        print(f"  {feat[j]}: row {a}={va}, row {b}={vb} "
              f"(row {better} is {hi}; reduce or split to lessen the smell)")
        reasons.append({"column": feat[j], "a": va, "b": vb})
    return better, reasons


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons = explain(sys.argv[1], a, b)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
