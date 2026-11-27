import sys
import csv
import json
import random


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def build(header, rows):
    goal_idx = header.index("Aws-theano-")
    ignore = {i for i, h in enumerate(header) if h and h[-1] == "X"}
    feat = [i for i, h in enumerate(header) if i != goal_idx and i not in ignore]
    X, y, ids = [], [], []
    cats = {i: {} for i in feat}
    for n, r in enumerate(rows):
        g = r[goal_idx].strip() if goal_idx < len(r) else "?"
        if g == "?" or g == "":
            continue
        try:
            gv = float(g)
        except ValueError:
            continue
        vec = []
        for i in feat:
            v = r[i].strip() if i < len(r) else "?"
            try:
                if v == "?":
                    raise ValueError
                vec.append(float(v))
            except ValueError:
                if v == "?":
                    vec.append(float("nan"))
                else:
                    vec.append(float(cats[i].setdefault(v, len(cats[i]))))
        X.append(vec)
        y.append(gv)
        ids.append(n)
    return X, y, ids


def pick(X, y, budget=12, seed=0):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    rng = random.Random(seed)
    A = np.array(X, dtype=float)
    col_med = np.nanmedian(np.where(np.isnan(A), np.nan, A), axis=0)
    col_med = np.where(np.isnan(col_med), 0, col_med)
    A = np.where(np.isnan(A), col_med, A)
    n = len(y)
    first = rng.sample(range(n), min(6, n))
    seen = list(first)
    if n > len(seen):
        m = RandomForestRegressor(n_estimators=200, random_state=seed)
        m.fit(A[seen], [y[i] for i in seen])
        pred = m.predict(A)
        order = sorted((i for i in range(n) if i not in set(seen)), key=lambda i: pred[i])
        seen += order[: budget - len(seen)]
    best = min(seen, key=lambda i: y[i])
    return best, seen


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, y, ids = build(header, rows)
    n = len(y)
    best, seen = pick(X, y)
    rng = random.Random(12345)
    rnd = rng.sample(range(n), min(12, n))
    rnd_best = min(rnd, key=lambda i: y[i])
    true_best = min(range(n), key=lambda i: y[i])

    vals = {"picker": y[best], "random": y[rnd_best], "best": y[true_best]}
    distinct = sorted(set(vals.values()))
    ranks = {k: distinct.index(v) for k, v in vals.items()}

    print(f"Rows with a known bill: {n}")
    print(f"Our picker (12 evaluations) chose row {ids[best]}: bill {y[best]:.6g}")
    print(f"Best of 12 random configs: row {ids[rnd_best]}: bill {y[rnd_best]:.6g}")
    print(f"Cheapest config ever seen: row {ids[true_best]}: bill {y[true_best]:.6g}")
    if y[best] <= y[rnd_best]:
        print("Our twelve are at least as cheap as the random twelve.")
    else:
        print("Our twelve were more expensive than the random twelve.")
    gap = y[best] - y[true_best]
    print(f"Gap to the cheapest known config: {gap:.6g}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": ids[best]}))


if __name__ == "__main__":
    main()
