import csv
import json
import sys
import random

import numpy as np
from sklearn.ensemble import RandomForestRegressor

BUDGET = 12


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return float("nan")
    low = s.lower()
    if low in ("true", "yes"):
        return 1.0
    if low in ("false", "no"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return float("nan")


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    X = np.array([[to_num(row[i]) if i < len(row) else float("nan") for i in feats]
                  for row in rows], dtype=float)
    G = np.array([[to_num(row[i]) if i < len(row) else float("nan") for i in goals]
                  for row in rows], dtype=float)
    G = np.nan_to_num(G, nan=0.0)
    med = np.nanmedian(X, axis=0) if len(X) else X
    med = np.nan_to_num(med, nan=0.0)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(med, idx[1])
    return header, X, G.sum(axis=1)


def picker(X, score, pool, rng):
    """Active search: look at goals of at most BUDGET rows."""
    seen = {}

    def look(i):
        seen[i] = score[i]  # the only place goals are read

    pool = list(pool)
    n0 = min(4, len(pool), BUDGET)
    for i in rng.sample(pool, n0):
        look(i)
    while len(seen) < min(BUDGET, len(pool)):
        rest = [i for i in pool if i not in seen]
        if not rest:
            break
        ids = list(seen)
        y = np.array([seen[i] for i in ids])
        if y.max() == y.min():
            look(rng.choice(rest))
            continue
        m = RandomForestRegressor(n_estimators=100, random_state=0)
        m.fit(X[ids], y)
        p = m.predict(X[rest]) + np.array([rng.random() * 1e-6 for _ in rest])
        look(rest[int(np.argmax(p))])
    best = max(seen, key=lambda i: (seen[i], -i))
    return best, len(seen)


def rank_of(val, all_vals):
    return len({v for v in all_vals if v > val})


def main():
    path = sys.argv[1]
    header, X, score = load(path)
    n = len(X)
    pool = list(range(n))
    if len(sys.argv) > 2:
        sel = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        sel = [i for i in sel if 0 <= i < n]
        if sel:
            pool = sorted(set(sel))
    rng = random.Random(1)
    pick, used = picker(X, score, pool, rng)
    rand_rows = rng.sample(pool, min(BUDGET, len(pool)))
    rand_score = max(score[i] for i in rand_rows)
    best_row = max(pool, key=lambda i: (score[i], -i))
    best_score = score[best_row]
    pick_score = score[pick]
    vals = [pick_score, rand_score, best_score]
    ranks = {"picker": rank_of(pick_score, vals),
             "random": rank_of(rand_score, vals),
             "best": rank_of(best_score, vals)}
    print(f"Rows considered: {len(pool)}; goals = Is_LM+ and Is_FE+ (score = sum, max 2)")
    print(f"Picker looked at {used} rows and chose row {pick} (score {pick_score:g})")
    print(f"12 random rows: best score {rand_score:g} (rows {sorted(rand_rows)})")
    print(f"Best row in codebase: row {best_row} (score {best_score:g})")
    print(f"Smelly share overall: {np.mean(score[pool] > 0):.3f}; "
          f"in random 12: {np.mean([score[i] > 0 for i in rand_rows]):.2f}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
