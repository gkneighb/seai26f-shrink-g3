import csv
import json
import random
import sys


def load(path, subset=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    goal_idx = [i for i, h in enumerate(header) if h.endswith("-")]
    gi = goal_idx[0]
    feat_idx = [i for i, h in enumerate(header)
                if i != gi and not h.endswith("X") and not h.endswith("+") and not h.endswith("-")]
    data = []
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        try:
            g = float(r[gi])
        except (ValueError, IndexError):
            continue
        feats = []
        for i in feat_idx:
            try:
                feats.append(float(r[i]))
            except (ValueError, IndexError):
                feats.append(None)
        data.append((n, feats, g))
    return header[gi], data


def normalise(data):
    k = len(data[0][1])
    cols = []
    for j in range(k):
        vals = [d[1][j] for d in data if d[1][j] is not None]
        if not vals:
            cols.append((0.0, 1.0, 0.0))
            continue
        lo, hi = min(vals), max(vals)
        cols.append((lo, hi - lo if hi > lo else 1.0, sum(vals) / len(vals)))
    out = {}
    for n, f, _ in data:
        v = []
        for j, x in enumerate(f):
            lo, sp, mean = cols[j]
            v.append(((mean if x is None else x) - lo) / sp)
        out[n] = v
    return out


def dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def picker(data, budget=12, seed=1):
    rng = random.Random(seed)
    X = normalise(data)
    goal = {n: g for n, _, g in data}
    ids = [n for n, _, _ in data]
    seen = {}
    init = min(5, budget)
    for n in rng.sample(ids, min(init, len(ids))):
        seen[n] = goal[n]
    while len(seen) < min(budget, len(ids)):
        ranked = sorted(seen, key=lambda n: seen[n])
        top = ranked[:2]
        # unevaluated row closest to the best seen so far (local search),
        # slightly favouring proximity to the top two
        cand = [n for n in ids if n not in seen]
        best = min(cand, key=lambda c: min(dist(X[c], X[t]) * (1 + 0.5 * i)
                                           for i, t in enumerate(top)))
        seen[best] = goal[best]
    pick = min(seen, key=lambda n: seen[n])
    return pick, seen


def dense_ranks(vals):
    uniq = sorted(set(vals.values()))
    return {k: uniq.index(v) for k, v in vals.items()}


def main():
    path = sys.argv[1]
    subset = set(int(x) for x in sys.argv[2:]) if len(sys.argv) > 2 else None
    name, data = load(path, subset)
    if not data:
        print("no usable rows")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return
    goal = {n: g for n, _, g in data}
    pick, seen = picker(data)
    rng = random.Random(12345)
    rand_ids = rng.sample(list(goal), min(12, len(goal)))
    rand_best = min(rand_ids, key=lambda n: goal[n])
    best = min(goal, key=lambda n: goal[n])

    vals = {"picker": goal[pick], "random": goal[rand_best], "best": goal[best]}
    ranks = dense_ranks(vals)

    print(f"Goal: {name} (lower is better); {len(data)} candidate configs")
    print(f"Our picker (looked at {len(seen)} configs): row {pick}, bill {goal[pick]:.6g}")
    print(f"12 random configs: best was row {rand_best}, bill {goal[rand_best]:.6g}")
    print(f"Cheapest config ever seen: row {best}, bill {goal[best]:.6g}")
    gap = goal[pick] - goal[best]
    print(f"Our pick is {gap:.6g} above the cheapest; random is {goal[rand_best] - goal[best]:.6g} above.")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
