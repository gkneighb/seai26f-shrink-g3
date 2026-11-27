import sys
import csv
import json
import random

import numpy as np


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def dense_ranks(vals):
    uniq = sorted(set(vals))
    return [uniq.index(v) for v in vals]


def pick_rows(X, y, cand, budget=12, seed=0):
    from sklearn.ensemble import RandomForestRegressor
    rng = random.Random(seed)
    n_init = min(6, budget, len(cand))
    seen = rng.sample(cand, n_init)
    while len(seen) < min(budget, len(cand)):
        rest = [i for i in cand if i not in seen]
        k = min(3, budget - len(seen), len(rest))
        model = RandomForestRegressor(n_estimators=100, random_state=seed)
        model.fit(X[seen], y[seen])
        pred = model.predict(X[rest])
        order = np.argsort(pred)[:k]
        seen += [rest[j] for j in order]
    best = min(seen, key=lambda i: y[i])
    return best, seen


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal_idx = header.index("Aws-theano-")
    feat_idx = [j for j, h in enumerate(header)
                if j != goal_idx and not h.endswith("X") and not h.endswith("+") and not h.endswith("-")]
    n = len(rows)
    y = np.array([to_float(r[goal_idx]) if goal_idx < len(r) else float("nan") for r in rows])
    X = np.array([[to_float(r[j]) if j < len(r) else float("nan") for j in feat_idx] for r in rows])
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)

    cand = [i for i in range(n) if not np.isnan(y[i])]
    if len(sys.argv) > 2:
        wanted = set()
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                try:
                    wanted.add(int(t))
                except ValueError:
                    pass
        sub = [i for i in cand if i in wanted]
        if sub:
            cand = sub

    pick, seen = pick_rows(X, y, cand, 12, seed=0)
    rng = random.Random(12345)
    rand_rows = rng.sample(cand, min(12, len(cand)))
    rand_best = min(rand_rows, key=lambda i: y[i])
    true_best = min(cand, key=lambda i: y[i])

    vals = [y[pick], y[rand_best], y[true_best]]
    ranks = dense_ranks(vals)

    print(f"Rows considered: {len(cand)}")
    print(f"My picker (12 evaluations): row {pick}, bill {y[pick]:.6g}")
    print(f"Best of 12 random configs: row {rand_best}, bill {y[rand_best]:.6g}")
    print(f"Cheapest config ever seen: row {true_best}, bill {y[true_best]:.6g}")
    print(f"Median bill over all rows: {np.median(y[cand]):.6g}")
    print("RESULT " + json.dumps({
        "ranks": {"picker": ranks[0], "random": ranks[1], "best": ranks[2]},
        "pick": int(pick),
    }))


if __name__ == "__main__":
    main()
