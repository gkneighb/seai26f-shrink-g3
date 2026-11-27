import csv
import json
import random
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def prepare(header, rows):
    gi = len(header) - 1
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            gi = i
    feats = [i for i, h in enumerate(header)
             if i != gi and not h.endswith("X")]
    goals = [num(r[gi]) if gi < len(r) else None for r in rows]
    cols = []
    for i in feats:
        vals = [num(r[i]) if i < len(r) else None for r in rows]
        good = [v for v in vals if v is not None]
        if len(good) >= 0.5 * len(vals) and good:
            lo, hi = min(good), max(good)
            mean = sum(good) / len(good)
            span = (hi - lo) or 1.0
            cols.append([(((v if v is not None else mean) - lo) / span)
                         for v in vals])
    X = [[c[k] for c in cols] for k in range(len(rows))]
    return X, goals


def dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def picker(X, goals, pool, rng, budget=12):
    seen = {}
    n0 = min(6, budget, len(pool))
    for i in rng.sample(pool, n0):
        seen[i] = goals[i]
    while len(seen) < min(budget, len(pool)):
        lo = min(seen.values())
        hi = max(seen.values())
        span = (hi - lo) or 1.0
        best, bs = None, None
        for i in pool:
            if i in seen:
                continue
            ds = sorted((dist(X[i], X[j]), g) for j, g in seen.items())[:3]
            w = [1.0 / (d + 1e-6) for d, _ in ds]
            pred = sum(wi * g for wi, (_, g) in zip(w, ds)) / sum(w)
            score = (pred - lo) / span - 0.3 * ds[0][0]
            if bs is None or score < bs:
                best, bs = i, score
        seen[best] = goals[best]
    pick = min(seen, key=lambda i: seen[i])
    return pick, seen


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, goals = prepare(header, rows)
    pool = [i for i, g in enumerate(goals) if g is not None]
    if len(sys.argv) > 2:
        sel = set()
        for a in sys.argv[2:]:
            try:
                sel.add(int(a))
            except ValueError:
                pass
        sub = [i for i in pool if i in sel]
        if sub:
            pool = sub
    rng = random.Random(12345)
    pick, seen = picker(X, goals, pool, rng)
    rnd = rng.sample(pool, min(12, len(pool)))
    rbest = min(rnd, key=lambda i: goals[i])
    best = min(pool, key=lambda i: goals[i])
    vals = {"picker": goals[pick], "random": goals[rbest], "best": goals[best]}
    distinct = sorted(set(vals.values()))
    ranks = {k: distinct.index(v) for k, v in vals.items()}

    print("Goal: %s (lower is better), %d candidate configs" % (header[-1], len(pool)))
    print("Our picker (looked at %d configs): row %d, bill %.6g" % (len(seen), pick, goals[pick]))
    print("Best of 12 random configs: row %d, bill %.6g" % (rbest, goals[rbest]))
    print("Cheapest config ever seen: row %d, bill %.6g" % (best, goals[best]))
    if goals[pick] <= goals[rbest]:
        print("Our pick is no more expensive than the best of 12 random configs.")
    else:
        print("Our pick was more expensive than the best of 12 random configs.")
    if goals[pick] == goals[best]:
        print("Our pick matches the cheapest known config.")
    else:
        print("Our pick costs %.3gx the cheapest known config." %
              (goals[pick] / goals[best] if goals[best] else float("inf")))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
