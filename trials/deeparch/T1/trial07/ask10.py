import csv
import json
import random
import sys

GOAL = "Aws-theano-"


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


def build(header, rows):
    gi = header.index(GOAL)
    feats = [i for i, h in enumerate(header) if i != gi and not h.endswith("X")]
    goals = [num(r[gi]) if gi < len(r) else None for r in rows]
    X = []
    for r in rows:
        X.append([num(r[i]) if i < len(r) else None for i in feats])
    nf = len(feats)
    lo = [None] * nf
    hi = [None] * nf
    for x in X:
        for j, v in enumerate(x):
            if v is not None:
                lo[j] = v if lo[j] is None else min(lo[j], v)
                hi[j] = v if hi[j] is None else max(hi[j], v)
    N = []
    for x in X:
        row = []
        for j, v in enumerate(x):
            if v is None or hi[j] == lo[j]:
                row.append(0.5)
            else:
                row.append((v - lo[j]) / (hi[j] - lo[j]))
        N.append(row)
    return goals, N


def dist(a, b):
    return sum((p - q) ** 2 for p, q in zip(a, b))


def picker(pool, goals, N, rng, budget=12):
    seen = {}
    init = rng.sample(pool, min(8, budget, len(pool)))
    for i in init:
        seen[i] = goals[i]
    while len(seen) < min(budget, len(pool)):
        best = min(seen, key=lambda k: seen[k])
        cands = [i for i in pool if i not in seen]
        # nearest unseen neighbour to current best
        nxt = min(cands, key=lambda i: dist(N[i], N[best]))
        seen[nxt] = goals[nxt]
    best = min(seen, key=lambda k: seen[k])
    return best, seen


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    goals, N = build(header, rows)
    valid = [i for i, g in enumerate(goals) if g is not None]
    if len(sys.argv) > 2:
        sel = set()
        for a in sys.argv[2:]:
            try:
                sel.add(int(a))
            except ValueError:
                pass
        pool = [i for i in valid if i in sel]
        if not pool:
            pool = valid
    else:
        pool = valid
    if not pool:
        print("no usable rows")
        print('RESULT {"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}')
        return

    rng = random.Random(12345)
    pick, seen = picker(pool, goals, N, rng)
    rrng = random.Random(987)
    rand = rrng.sample(pool, min(12, len(pool)))
    rand_best = min(rand, key=lambda i: goals[i])
    best = min(pool, key=lambda i: goals[i])

    vp, vr, vb = goals[pick], goals[rand_best], goals[best]
    vals = {"picker": vp, "random": vr, "best": vb}
    ranks = {k: len({v2 for v2 in vals.values() if v2 < v}) for k, v in vals.items()}

    print("Training bill (lower is better), %d candidate configs" % len(pool))
    print("My picker (12 evaluated): row %d, bill %.4g" % (pick, vp))
    print("Best of 12 random configs: row %d, bill %.4g" % (rand_best, vr))
    print("Cheapest config ever seen: row %d, bill %.4g" % (best, vb))
    if vp < vr:
        print("My pick is cheaper than the random dozen.")
    elif vp > vr:
        print("The random dozen did better than my pick this time.")
    else:
        print("My pick ties the random dozen.")
    if vp == vb:
        print("My pick matches the cheapest config.")
    else:
        print("My pick is %.4g above the cheapest config." % (vp - vb))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
