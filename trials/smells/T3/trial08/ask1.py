import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return 0.0


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    # Columns used as features: numeric, not goals, not ignored
    feats = [h for h in header if h not in goals and not h.endswith("X") and h[0].isupper()]
    cols = {h: [num(r[idx[h]]) if idx[h] < len(r) else 0.0 for r in rows] for h in feats}
    gcols = {g: [num(r[idx[g]]) if idx[g] < len(r) else 0.0 for r in rows] for g in goals}
    n = len(rows)
    scores = [0.0] * n

    # Try a supervised model if both classes exist
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        X = np.array([[cols[h][i] for h in feats] for i in range(n)])
        total = np.zeros(n)
        used = False
        for g in goals:
            y = np.array(gcols[g])
            if len(set(y.tolist())) < 2:
                continue
            clf = RandomForestClassifier(n_estimators=200, random_state=0, class_weight="balanced",
                                         min_samples_leaf=2, oob_score=True, bootstrap=True)
            clf.fit(X, y)
            p = clf.oob_decision_function_[:, list(clf.classes_).index(1.0)]
            p = np.nan_to_num(p)
            total += p
            used = True
        if used:
            # combine with the actual labels as a tiebreak
            for i in range(n):
                scores[i] = float(total[i]) + 0.01 * sum(gcols[g][i] for g in goals)
            return scores
    except Exception:
        pass

    for i in range(n):
        scores[i] = sum(gcols[g][i] for g in goals)
    return scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    best = order[:5]
    print("Top 5 smelliest methods (row numbers, 0-based) with score:")
    for i in best:
        print(f"row {i}: score {scores[i]:.3f}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
