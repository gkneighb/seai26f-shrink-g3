import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return float("nan")


def predicted_probs(X, y):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    y = np.asarray(y)
    n = len(y)
    pos = int(y.sum())
    if pos == 0 or pos == n:
        return np.full(n, float(pos > 0))
    k = min(5, pos, n - pos)
    clf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1,
                                 class_weight="balanced")
    if k < 2:
        clf.fit(X, y)
        return clf.predict_proba(X)[:, 1]
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    return cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]


def main():
    import numpy as np
    path = sys.argv[1]
    header, rows = load(path)
    goals = [c for c in header if c.endswith("+")]
    gidx = [header.index(g) for g in goals]
    fidx = [i for i, c in enumerate(header)
            if i not in gidx and not c.endswith("X")]
    n = len(rows)
    data = np.array([[to_float(r[i]) if i < len(r) else float("nan")
                      for i in fidx] for r in rows], dtype=float)
    med = np.nanmedian(np.where(np.isfinite(data), data, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for j in range(data.shape[1]):
        bad = ~np.isfinite(data[:, j])
        data[bad, j] = med[j]

    labels = np.zeros((n, len(gidx)))
    for k, gi in enumerate(gidx):
        for i, r in enumerate(rows):
            v = to_float(r[gi]) if gi < len(r) else float("nan")
            labels[i, k] = v if v == v else 0.0

    prob = np.zeros(n)
    for k in range(len(gidx)):
        prob += predicted_probs(data, (labels[:, k] > 0.5).astype(int))

    actual = labels.sum(axis=1)
    score = actual + 0.5 * prob / max(1, len(gidx))

    candidates = list(range(n))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for tok in a.replace(",", " ").split():
                try:
                    k = int(tok)
                    if 0 <= k < n:
                        sel.append(k)
                except ValueError:
                    pass
        if sel:
            candidates = sel

    order = sorted(candidates, key=lambda i: (-score[i], i))
    best = order[:5]

    print("Smelliest methods (rows numbered from 0), ranked by number of smells "
          "(Is_LM+, Is_FE+), ties broken by model-estimated smell probability:")
    for i in best:
        smells = [g for g, k in zip(goals, range(len(goals))) if labels[i, k] > 0.5]
        loc = rows[i][header.index("LOC_method")] if "LOC_method" in header else "?"
        cyc = rows[i][header.index("CYCLO_method")] if "CYCLO_method" in header else "?"
        print(f"row {i}: smells={smells or 'none'} LOC={loc} CYCLO={cyc} "
              f"score={score[i]:.3f}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
