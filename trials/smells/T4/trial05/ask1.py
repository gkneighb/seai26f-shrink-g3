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
    v = v.strip()
    if v == "?" or v == "":
        return None
    if v.lower() == "true":
        return 1.0
    if v.lower() == "false":
        return 0.0
    try:
        return float(v)
    except ValueError:
        return None


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in ("Is_LM+", "Is_FE+") if h in idx]
    feats = [h for h in header if h not in goals and h[:1].isupper() and not h.endswith("X")]
    data = [[to_num(r[idx[h]]) if idx[h] < len(r) else None for h in feats] for r in rows]
    y = []
    for r in rows:
        s = 0.0
        for g in goals:
            v = to_num(r[idx[g]]) if idx[g] < len(r) else None
            s += v or 0.0
        y.append(s)

    scores = None
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        X = np.array([[np.nan if v is None else v for v in row] for row in data], dtype=float)
        med = np.nanmedian(X, axis=0)
        med = np.where(np.isnan(med), 0, med)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(med, inds[1])
        yy = np.array([int(v > 0) for v in y])
        if yy.sum() > 0 and yy.sum() < len(yy):
            clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1,
                                         class_weight="balanced", min_samples_leaf=2)
            clf.fit(X, yy)
            p = clf.predict_proba(X)[:, 1]
            # combine with the number of goals met
            scores = [float(p[i]) + 0.5 * y[i] for i in range(len(y))]
    except Exception:
        scores = None
    if scores is None:
        scores = list(y)
    return scores, y, feats


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores, y, feats = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    top = order[:5]
    print("Smelliest methods (row numbers, 0-based), best first:")
    for i in top:
        print("row %d: score %.3f, smells (LM+,FE+) total = %d" % (i, scores[i], int(y[i])))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
