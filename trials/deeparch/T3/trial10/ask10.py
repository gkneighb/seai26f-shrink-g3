import csv
import json
import sys
import random

import numpy as np


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def build(header, rows, allowed):
    goal_idx = len(header) - 1
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal_idx = i
    feat_idx = [i for i, h in enumerate(header)
                if i != goal_idx and not h.endswith("X")]
    ids, y = [], []
    for n, r in enumerate(rows):
        if allowed is not None and n not in allowed:
            continue
        try:
            g = float(r[goal_idx])
        except (ValueError, IndexError):
            continue
        ids.append(n)
        y.append(g)
    cols = []
    for i in feat_idx:
        raw = [rows[n][i] if i < len(rows[n]) else "?" for n in ids]
        try:
            col = [np.nan if v.strip() == "?" else float(v) for v in raw]
        except ValueError:
            cats = {}
            col = []
            for v in raw:
                if v.strip() == "?":
                    col.append(np.nan)
                else:
                    col.append(float(cats.setdefault(v, len(cats))))
        col = np.array(col, dtype=float)
        if np.isnan(col).all():
            col = np.zeros(len(col))
        else:
            col[np.isnan(col)] = np.nanmedian(col)
        cols.append(col)
    X = np.column_stack(cols) if cols else np.zeros((len(ids), 1))
    return ids, X, np.array(y), header[goal_idx]


def pick(X, y, budget=12, seed=0):
    from sklearn.ensemble import RandomForestRegressor
    rng = random.Random(seed)
    n = len(y)
    budget = min(budget, n)
    first = min(6, budget)
    seen = rng.sample(range(n), first)
    if budget > first:
        model = RandomForestRegressor(n_estimators=200, random_state=seed)
        model.fit(X[seen], y[seen])
        pred = model.predict(X)
        order = [i for i in np.argsort(pred) if i not in set(seen)]
        seen += [int(i) for i in order[:budget - first]]
    best = min(seen, key=lambda i: y[i])
    return best, seen


def dense_ranks(values):
    uniq = sorted(set(values.values()))
    return {k: uniq.index(v) for k, v in values.items()}


def main():
    path = sys.argv[1]
    allowed = None
    if len(sys.argv) > 2:
        allowed = set(int(a) for a in sys.argv[2:])
    header, rows = load(path)
    ids, X, y, gname = build(header, rows, allowed)
    n = len(y)
    pi, seen = pick(X, y)
    rng = random.Random(12345)
    rnd = rng.sample(range(n), min(12, n))
    rbest = min(rnd, key=lambda i: y[i])
    bi = int(np.argmin(y))
    vals = {"picker": float(y[pi]), "random": float(y[rbest]), "best": float(y[bi])}
    ranks = dense_ranks(vals)
    print(f"Goal: {gname} (lower is better), {n} candidate rows")
    print(f"Our picker (12 evaluated): row {ids[pi]}, bill {vals['picker']:.6g}")
    print(f"Best of 12 random configs: row {ids[rbest]}, bill {vals['random']:.6g}")
    print(f"Cheapest config ever seen: row {ids[bi]}, bill {vals['best']:.6g}")
    print(f"Median bill over all rows: {float(np.median(y)):.6g}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(ids[pi])}))


if __name__ == "__main__":
    main()
