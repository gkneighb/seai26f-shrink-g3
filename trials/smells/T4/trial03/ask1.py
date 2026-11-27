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


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    path = sys.argv[1]
    header, rows = load(path)
    n = len(rows)
    subset = None
    if len(sys.argv) > 2:
        subset = []
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                try:
                    k = int(t)
                    if 0 <= k < n:
                        subset.append(k)
                except ValueError:
                    pass
        if not subset:
            subset = None

    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    numeric = [i for i, h in enumerate(header)
               if h[:1].isupper() and i not in goals and not h.endswith("X")]

    X = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in numeric]
                  for r in rows])
    X = np.nan_to_num(X, nan=0.0)
    G = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in goals]
                  for r in rows])
    G = np.nan_to_num(G, nan=0.0)

    label_score = G.sum(axis=1)
    prob = np.zeros(n)
    for j in range(G.shape[1]):
        y = (G[:, j] > 0.5).astype(int)
        if y.min() != y.max():
            clf = RandomForestClassifier(n_estimators=100, random_state=0,
                                         class_weight="balanced", n_jobs=-1)
            clf.fit(X, y)
            prob += clf.predict_proba(X)[:, 1]
    score = label_score + 0.5 * prob

    candidates = subset if subset is not None else list(range(n))
    ranked = sorted(candidates, key=lambda i: (-score[i], i))
    best = ranked[:5]

    print("Smelliest methods (rows numbered from 0), best first:")
    for i in best:
        flags = ", ".join(f"{header[g]}={int(G[i, k])}" for k, g in enumerate(goals))
        print(f"row {i}: {flags}, score={score[i]:.3f}")
    print("RESULT " + json.dumps({"best": [int(i) for i in best]}))


if __name__ == "__main__":
    main()
