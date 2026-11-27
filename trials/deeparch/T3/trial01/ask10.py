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


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return float("nan")


def build(header, rows):
    goal_idx = header.index("Aws-theano-")
    feat_idx = [i for i, h in enumerate(header)
                if i != goal_idx and not h.endswith("X")]
    X = [[to_float(r[i]) if i < len(r) else float("nan") for i in feat_idx] for r in rows]
    y = [to_float(r[goal_idx]) if goal_idx < len(r) else float("nan") for r in rows]
    return X, y


def pick_model(X, y, pool, budget=12, seed=0):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    rng = random.Random(seed)
    Xa = np.array(X, dtype=float)
    med = np.nanmedian(Xa, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(Xa))
    Xa[idx] = np.take(med, idx[1])

    n_init = min(6, budget, len(pool))
    seen = rng.sample(pool, n_init)
    while len(seen) < min(budget, len(pool)):
        rest = [p for p in pool if p not in seen]
        m = RandomForestRegressor(n_estimators=100, random_state=seed)
        m.fit(Xa[seen], [y[i] for i in seen])
        pred = m.predict(Xa[rest])
        # pick the lowest predicted bill
        seen.append(rest[int(np.argmin(pred))])
    best = min(seen, key=lambda i: y[i])
    return best, seen


def rank_of(v, vals):
    return len(set(x for x in vals if x < v))


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, y = build(header, rows)
    valid = [i for i in range(len(rows)) if y[i] == y[i]]
    if len(sys.argv) > 2:
        want = set()
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                try:
                    want.add(int(t))
                except ValueError:
                    pass
        sub = [i for i in valid if i in want]
        if sub:
            valid = sub

    pick, seen = pick_model(X, y, valid)
    rng = random.Random(12345)
    rand = rng.sample(valid, min(12, len(valid)))
    rand_best = min(rand, key=lambda i: y[i])
    best = min(valid, key=lambda i: y[i])

    vals = [y[pick], y[rand_best], y[best]]
    ranks = {"picker": rank_of(y[pick], vals),
             "random": rank_of(y[rand_best], vals),
             "best": rank_of(y[best], vals)}

    print("Training bill (lower is better), %d candidate configs" % len(valid))
    print("Our picker (12 evaluations): row %d, bill %.4f" % (pick, y[pick]))
    print("Best of 12 random configs: row %d, bill %.4f" % (rand_best, y[rand_best]))
    print("Cheapest config ever seen: row %d, bill %.4f" % (best, y[best]))
    if y[pick] < y[rand_best]:
        print("Our pick is cheaper than the best random config.")
    elif y[pick] == y[rand_best]:
        print("Our pick ties the best random config.")
    else:
        print("Our pick is costlier than the best random config.")
    if y[pick] == y[best]:
        print("Our pick matches the cheapest known config.")
    else:
        print("Our pick is %.4f above the cheapest known config." % (y[pick] - y[best]))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
