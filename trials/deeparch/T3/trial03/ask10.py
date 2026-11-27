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
    gi = header.index("Aws-theano-")
    feat_idx = [i for i, h in enumerate(header)
                if i != gi and not h.endswith("X")]
    goal = []
    for r in rows:
        v = r[gi].strip()
        try:
            goal.append(float(v) if v != "?" else None)
        except ValueError:
            goal.append(None)
    cols = []
    for i in feat_idx:
        vals = [r[i].strip() if i < len(r) else "?" for r in rows]
        try:
            nums = [None if v == "?" else float(v) for v in vals]
            known = sorted(x for x in nums if x is not None)
            med = known[len(known) // 2] if known else 0.0
            cols.append([med if x is None else x for x in nums])
        except ValueError:
            cats = sorted(set(v for v in vals if v != "?"))
            for c in cats:
                cols.append([1.0 if v == c else 0.0 for v in vals])
    X = [[c[k] for c in cols] for k in range(len(rows))]
    return X, goal


def pick_row(X, goal, cand, budget=12, seed=0):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    rng = random.Random(seed)
    init = min(6, budget)
    seen = rng.sample(cand, min(init, len(cand)))
    seen_set = set(seen)
    Xa = np.array(X, dtype=float)
    while len(seen) < min(budget, len(cand)):
        m = RandomForestRegressor(n_estimators=100, random_state=seed)
        m.fit(Xa[seen], [goal[i] for i in seen])
        rest = [i for i in cand if i not in seen_set]
        pred = m.predict(Xa[rest])
        j = rest[int(np.argmin(pred))]
        seen.append(j)
        seen_set.add(j)
    return min(seen, key=lambda i: goal[i]), seen


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, goal = build(header, rows)
    cand = [i for i in range(len(rows)) if goal[i] is not None]
    if len(sys.argv) > 2:
        sel = set(int(a) for a in sys.argv[2:])
        c2 = [i for i in cand if i in sel]
        if c2:
            cand = c2
    pick, seen = pick_row(X, goal, cand)
    rng = random.Random(12345)
    rnd = rng.sample(cand, min(12, len(cand)))
    rnd_best = min(rnd, key=lambda i: goal[i])
    best = min(cand, key=lambda i: goal[i])
    vals = {"picker": goal[pick], "random": goal[rnd_best], "best": goal[best]}
    distinct = sorted(set(vals.values()))
    ranks = {k: distinct.index(v) for k, v in vals.items()}
    print(f"Picker (12 evaluated configs): row {pick}, bill {vals['picker']}")
    print(f"Random 12 configs: best row {rnd_best}, bill {vals['random']}")
    print(f"Cheapest config in data: row {best}, bill {vals['best']}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
