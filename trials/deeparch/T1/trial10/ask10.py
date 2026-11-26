import csv
import json
import random
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    goal_idx = header.index("Aws-theano-")
    feats = [i for i in range(len(header)) if i != goal_idx]
    X, y = [], []
    for r in rows:
        def num(s):
            try:
                return float(s)
            except (ValueError, TypeError):
                return None
        X.append([num(r[i]) if i < len(r) else None for i in feats])
        y.append(num(r[goal_idx]) if goal_idx < len(r) else None)
    return header, X, y


def normalise(X):
    n = len(X[0]) if X else 0
    lo = [min((x[j] for x in X if x[j] is not None), default=0.0) for j in range(n)]
    hi = [max((x[j] for x in X if x[j] is not None), default=1.0) for j in range(n)]
    out = []
    for x in X:
        out.append([
            None if x[j] is None else (x[j] - lo[j]) / ((hi[j] - lo[j]) or 1.0)
            for j in range(n)
        ])
    return out


def dist(a, b):
    s = 0.0
    for p, q in zip(a, b):
        if p is None or q is None:
            continue
        s += (p - q) ** 2
    return s


def picker(Xn, y, valid, budget=12, seed=0):
    rng = random.Random(seed)
    first = min(6, budget, len(valid))
    seen = rng.sample(valid, first)
    seen_set = set(seen)
    while len(seen) < min(budget, len(valid)):
        best = min(seen, key=lambda i: y[i])
        cand = [i for i in valid if i not in seen_set]
        nxt = min(cand, key=lambda i: dist(Xn[i], Xn[best]))
        seen.append(nxt)
        seen_set.add(nxt)
    pick = min(seen, key=lambda i: y[i])
    return pick, seen


def main():
    path = sys.argv[1]
    header, X, y = load(path)
    valid = [i for i, v in enumerate(y) if v is not None]
    if not valid:
        print("No usable rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return
    Xn = normalise(X)
    pick, seen = picker(Xn, y, valid)
    rng = random.Random(12345)
    rand = rng.sample(valid, min(12, len(valid)))
    rand_best = min(rand, key=lambda i: y[i])
    best = min(valid, key=lambda i: y[i])

    vals = {"picker": y[pick], "random": y[rand_best], "best": y[best]}
    distinct = sorted(set(vals.values()))
    ranks = {k: distinct.index(v) for k, v in vals.items()}

    print("Training bill (lower is better), %d configs in the data" % len(valid))
    print("Our picker (12 evaluated): row %d, bill %.6g" % (pick, y[pick]))
    print("Best of 12 random configs: row %d, bill %.6g" % (rand_best, y[rand_best]))
    print("Cheapest config ever seen: row %d, bill %.6g" % (best, y[best]))
    if y[pick] <= y[rand_best]:
        print("Our pick is at least as cheap as the best random draw.")
    else:
        print("Our pick is more expensive than the best random draw.")
    if y[pick] == y[best]:
        print("Our pick matches the cheapest config.")
    else:
        print("Our pick is %.6g above the cheapest config." % (y[pick] - y[best]))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
