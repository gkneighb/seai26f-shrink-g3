import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [idx[g] for g in ("Is_LM+", "Is_FE+") if g in idx]
    feats = [i for i, h in enumerate(header)
             if i not in goals and h[:1].isupper() and not h.endswith("X")]
    data = [[num(r[i]) if i < len(r) else None for i in feats] for r in rows]
    y = []
    for r in rows:
        s = 0.0
        for g in goals:
            v = num(r[g]) if g < len(r) else None
            s += v if v else 0.0
        y.append(s)
    # Try a model; fall back to heuristic
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        X = np.array([[0.0 if v is None else v for v in d] for d in data])
        yb = np.array([1 if v > 0 else 0 for v in y])
        if yb.sum() >= 2 and yb.sum() < len(yb):
            clf = RandomForestClassifier(n_estimators=200, random_state=1,
                                         class_weight="balanced", n_jobs=-1)
            clf.fit(X, yb)
            p = clf.predict_proba(X)[:, 1]
            return list(p), y
    except Exception:
        pass
    names = [header[i] for i in feats]
    key = [names.index(n) for n in ("LOC_method", "CYCLO_method", "ATFD_method") if n in names]
    sc = [sum(d[k] or 0 for k in key) for d in data]
    return sc, y


def main():
    header, rows = load(sys.argv[1])
    scores, y = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: (-scores[i], -y[i]))
    best = order[:5]
    print("Top 5 smelliest methods (row numbers, 0-based), ranked by model score:")
    for i in best:
        print(f"row {i}: score={scores[i]:.3f} known_smell_count={y[i]:.0f}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
