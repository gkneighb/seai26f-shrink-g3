import csv
import json
import sys
import random

import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def rank_of(value, all_values):
    return sum(1 for v in set(all_values) if v < value)


def pick_rows(X, y, valid, budget=12, seed=0):
    from sklearn.ensemble import RandomForestRegressor
    rng = random.Random(seed)
    n_init = budget // 2
    seen = rng.sample(valid, min(n_init, len(valid)))
    model = RandomForestRegressor(n_estimators=200, random_state=seed)
    model.fit(X[seen], y[seen])
    pred = model.predict(X[valid])
    order = [valid[i] for i in np.argsort(pred)]
    seen_set = set(seen)
    for r in order:
        if len(seen) >= budget:
            break
        if r not in seen_set:
            seen.append(r)
            seen_set.add(r)
    best = min(seen, key=lambda r: y[r])
    return best, seen


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal_idx = len(header) - 1
    feat_idx = [i for i, h in enumerate(header)
                if i != goal_idx and not h.endswith("X")]
    n = len(rows)
    y = np.array([to_float(r[goal_idx]) if goal_idx < len(r) else float("nan")
                  for r in rows])
    X = np.array([[to_float(r[i]) if i < len(r) else float("nan")
                   for i in feat_idx] for r in rows])
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    valid = [i for i in range(n) if not np.isnan(y[i])]
    vals = [y[i] for i in valid]

    pick, seen = pick_rows(X, y, valid)
    rng = random.Random(12345)
    rnd = rng.sample(valid, min(12, len(valid)))
    rnd_best = min(rnd, key=lambda r: y[r])
    best = min(valid, key=lambda r: y[r])

    pv, rv, bv = y[pick], y[rnd_best], y[best]
    ranks = {"picker": rank_of(pv, vals), "random": rank_of(rv, vals),
             "best": rank_of(bv, vals)}

    print(f"Rows in data: {n} (with a known bill: {len(valid)})")
    print(f"Our pick (best of 12 inspected configs): row {pick}, bill {pv:.6g}")
    print(f"Best of 12 random configs: row {rnd_best}, bill {rv:.6g}")
    print(f"Cheapest config in the data: row {best}, bill {bv:.6g}")
    if pv < rv:
        print("Our pick is cheaper than the best of the random twelve.")
    elif pv > rv:
        print("The random twelve did better than our pick this time.")
    else:
        print("Our pick and the random twelve tie.")
    if pv == bv:
        print("Our pick matches the cheapest config seen.")
    else:
        print(f"Our pick is {pv - bv:.6g} above the cheapest config.")
    for a in sys.argv[2:]:
        try:
            r = int(a)
            print(f"Row {r}: bill {y[r]:.6g}")
        except (ValueError, IndexError):
            pass
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
