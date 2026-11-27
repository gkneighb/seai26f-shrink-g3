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


def build(header, rows):
    # roles: trailing X = ignore; trailing +/- = goal; others features
    goal_idx = None
    feat_idx = []
    for i, name in enumerate(header):
        if name.endswith("X"):
            continue
        if name.endswith("-") or name.endswith("+"):
            if goal_idx is None:
                goal_idx = i
            continue
        feat_idx.append(i)
    sign = 1.0 if header[goal_idx].endswith("-") else -1.0
    X = np.array([[to_float(r[i]) if i < len(r) else float("nan") for i in feat_idx] for r in rows])
    y = np.array([to_float(r[goal_idx]) if goal_idx < len(r) else float("nan") for r in rows])
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(med, inds[1])
    return X, y * sign, sign, header[goal_idx]


def pick_twelve(X, cost, cand, budget=12, seed=0):
    from sklearn.ensemble import RandomForestRegressor
    rng = random.Random(seed)
    cand = list(cand)
    seen = rng.sample(cand, min(5, len(cand)))
    while len(seen) < min(budget, len(cand)):
        model = RandomForestRegressor(n_estimators=200, random_state=seed)
        model.fit(X[seen], cost[seen])
        rest = [i for i in cand if i not in set(seen)]
        pred = model.predict(X[rest])
        seen.append(rest[int(np.argmin(pred))])
    best = min(seen, key=lambda i: cost[i])
    return best, seen


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, cost, sign, gname = build(header, rows)
    valid = [i for i in range(len(rows)) if not np.isnan(cost[i])]
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                try:
                    subset.add(int(t))
                except ValueError:
                    pass
        sub = [i for i in valid if i in subset]
        if sub:
            valid = sub

    pick, seen = pick_twelve(X, cost, valid)
    rng = random.Random(12345)
    rand = rng.sample(valid, min(12, len(valid)))
    rand_best = min(rand, key=lambda i: cost[i])
    true_best = min(valid, key=lambda i: cost[i])

    vals = {"picker": cost[pick], "random": cost[rand_best], "best": cost[true_best]}
    distinct = sorted(set(vals.values()))
    ranks = {k: distinct.index(v) for k, v in vals.items()}

    def show(v):
        return sign * v

    print(f"Goal: {gname} (lower is better)")
    print(f"Our picker (12 evaluated configs): row {pick}, bill {show(cost[pick]):.6g}")
    print(f"Best of 12 random configs: row {rand_best}, bill {show(cost[rand_best]):.6g}")
    print(f"Cheapest config ever seen: row {true_best}, bill {show(cost[true_best]):.6g}")
    if ranks["picker"] < ranks["random"]:
        print("Our pick beats the random twelve.")
    elif ranks["picker"] == ranks["random"]:
        print("Our pick ties the random twelve.")
    else:
        print("Our pick is worse than the random twelve.")
    if ranks["picker"] == ranks["best"]:
        print("Our pick matches the cheapest config seen.")
    else:
        print("Our pick does not match the cheapest config seen.")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
