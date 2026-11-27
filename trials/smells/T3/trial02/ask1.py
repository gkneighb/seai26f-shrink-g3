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


def build(header, rows):
    import numpy as np
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    X = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in feats] for r in rows])
    Y = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in goals] for r in rows])
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    Y = np.nan_to_num(Y, nan=0.0)
    return X, Y, [header[i] for i in goals]


def model_scores(X, Y):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_predict
    total = np.zeros(len(X))
    for j in range(Y.shape[1]):
        y = (Y[:, j] > 0).astype(int)
        if y.sum() < 2 or (1 - y).sum() < 2:
            total += y
            continue
        k = int(min(5, y.sum(), (1 - y).sum()))
        clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
        p = cross_val_predict(clf, X, y, cv=k, method="predict_proba")[:, 1]
        total += p
    return total


def main():
    import numpy as np
    path = sys.argv[1]
    header, rows = load(path)
    X, Y, goal_names = build(header, rows)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").replace("[", " ").replace("]", " ").split():
                if t.isdigit() and int(t) < len(rows):
                    sel.append(int(t))
        if sel:
            cand = sel
    try:
        ms = model_scores(X, Y)
    except Exception:
        ms = np.zeros(len(X))
    labels = Y.sum(axis=1)
    score = labels + 0.5 * ms / max(Y.shape[1], 1)
    order = sorted(cand, key=lambda i: -score[i])
    best = order[:5]
    print("Smelliest methods to review first (row numbers from 0):")
    for r in best:
        flags = ", ".join(f"{g}={int(Y[r][k])}" for k, g in enumerate(goal_names))
        print(f"  row {r}: {flags}, model smell score={ms[r]:.2f}")
    print("RESULT " + json.dumps({"best": [int(r) for r in best]}))


if __name__ == "__main__":
    main()
