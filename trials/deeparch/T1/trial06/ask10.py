import csv
import json
import random
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def find_goal(header):
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            return i, h.endswith("+")
    return len(header) - 1, False


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def build(header, rows, gi):
    feat_idx = [i for i, h in enumerate(header)
                if i != gi and not h.endswith("X")]
    cats = {}
    X = []
    for r in rows:
        v = []
        for i in feat_idx:
            s = r[i].strip() if i < len(r) else "?"
            if s == "?":
                v.append(None)
                continue
            f = to_float(s)
            if f is None:
                d = cats.setdefault(i, {})
                f = float(d.setdefault(s, len(d)))
            v.append(f)
        X.append(v)
    n = len(feat_idx)
    lo = [None] * n
    hi = [None] * n
    for v in X:
        for j, x in enumerate(v):
            if x is None:
                continue
            lo[j] = x if lo[j] is None else min(lo[j], x)
            hi[j] = x if hi[j] is None else max(hi[j], x)
    for v in X:
        for j in range(n):
            if v[j] is None:
                v[j] = 0.5
            else:
                span = hi[j] - lo[j]
                v[j] = (v[j] - lo[j]) / span if span > 0 else 0.5
    return X


def dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def picker(X, goal, pool, sign, budget=12):
    rng = random.Random(1)
    cand = list(pool)
    first = rng.sample(cand, min(6, len(cand), budget))
    seen = {i: goal[i] * sign for i in first}  # lower is better
    while len(seen) < min(budget, len(cand)):
        # best so far; probe nearest unseen neighbours of top two
        ranked = sorted(seen, key=seen.get)[:2]
        best_next, bd = None, None
        for c in cand:
            if c in seen:
                continue
            d = min(dist(X[c], X[b]) for b in ranked)
            if bd is None or d < bd:
                bd, best_next = d, c
        seen[best_next] = goal[best_next] * sign
    pick = min(seen, key=seen.get)
    return pick, len(seen)


def rank_of(v, vals):
    return len(set(x for x in vals if x < v))


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi, maximise = find_goal(header)
    sign = -1.0 if maximise else 1.0
    goal = {}
    for i, r in enumerate(rows):
        g = to_float(r[gi]) if gi < len(r) else None
        if g is not None:
            goal[i] = g
    pool = sorted(goal)
    if len(sys.argv) > 2:
        sel = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                if p.lstrip("-").isdigit():
                    sel.add(int(p))
        sub = [i for i in pool if i in sel]
        if sub:
            pool = sub
    X = build(header, rows, gi)

    pick, used = picker(X, goal, pool, sign)
    rng = random.Random(12345)
    rand_rows = rng.sample(pool, min(12, len(pool)))
    rand_best = min(rand_rows, key=lambda i: goal[i] * sign)
    true_best = min(pool, key=lambda i: goal[i] * sign)

    vals = {
        "picker": goal[pick] * sign,
        "random": goal[rand_best] * sign,
        "best": goal[true_best] * sign,
    }
    allv = list(vals.values())
    ranks = {k: rank_of(v, allv) for k, v in vals.items()}

    print(f"Goal: {header[gi]} ({'higher' if maximise else 'lower'} is better)")
    print(f"Rows considered: {len(pool)}")
    print(f"Our picker (looked at {used} rows): row {pick}, bill {goal[pick]:.6g}")
    print(f"Best of 12 random configs: row {rand_best}, bill {goal[rand_best]:.6g}")
    print(f"Cheapest config ever seen: row {true_best}, bill {goal[true_best]:.6g}")
    print(f"Ranks (0 = best): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
