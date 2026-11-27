import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def to_num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return 0.0


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in ("Is_LM+", "Is_FE+") if h in idx]
    feats = [h for h in header if h not in goals]
    num_feats = [h for h in feats if h[:1].isupper()]

    # Standardize numeric features
    cols = {}
    for h in num_feats:
        vals = [to_num(r[idx[h]]) if idx[h] < len(r) else 0.0 for r in rows]
        m = sum(vals) / len(vals) if vals else 0.0
        var = sum((v - m) ** 2 for v in vals) / len(vals) if vals else 0.0
        sd = var ** 0.5 or 1.0
        cols[h] = [(v - m) / sd for v in vals]

    # Try a supervised model if goals exist
    scores = None
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        X = np.array([[cols[h][i] for h in num_feats] for i in range(len(rows))])
        y = np.zeros(len(rows))
        for g in goals:
            y += np.array([to_num(r[idx[g]]) for r in rows])
        if len(set(y.tolist())) > 1:
            yb = (y > 0).astype(int)
            clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                         class_weight="balanced", oob_score=True,
                                         min_samples_leaf=2, n_jobs=-1)
            clf.fit(X, yb)
            p = clf.oob_decision_function_[:, 1]
            p = np.nan_to_num(p)
            scores = (p + 0.001 * y).tolist()
    except Exception:
        scores = None

    if scores is None:
        key = [h for h in ("LOC_method", "CYCLO_method", "ATFD_method",
                           "FDP_method", "MAXNESTING_method", "CFNAMM_method")
               if h in cols]
        scores = [sum(cols[h][i] for h in key) for i in range(len(rows))]
    return scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    top = order[:5]
    print("Smelliest methods (row numbers, 0-based), most smelly first:")
    for i in top:
        print(f"row {i}: score {scores[i]:.3f}")
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
