import csv
import json
import random
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def prepare(header, rows):
    gi = len(header) - 1
    feats = [i for i, h in enumerate(header)
             if i != gi and not h.endswith("X")]
    goals = {}
    for n, r in enumerate(rows):
        if len(r) > gi:
            g = num(r[gi])
            if g is not None:
                goals[n] = g
    return gi, feats, goals


def make_dist(rows, feats):
    spans = {}
    for i in feats:
        vals = [num(r[i]) for r in rows if len(r) > i and num(r[i]) is not None]
        spans[i] = (max(vals) - min(vals)) if vals else 1.0
        if spans[i] == 0:
            spans[i] = 1.0

    def dist(a, b):
        d = 0.0
        for i in feats:
            x = rows[a][i] if len(rows[a]) > i else "?"
            y = rows[b][i] if len(rows[b]) > i else "?"
            fx, fy = num(x), num(y)
            if fx is not None and fy is not None:
                d += abs(fx - fy) / spans[i]
            elif x == y:
                pass
            else:
                d += 1.0
        return d
    return dist


def picker(pool, goals, dist, budget=12, seed=1):
    rng = random.Random(seed)
    pool = list(pool)
    init = min(6, budget, len(pool))
    seen = {}
    for n in rng.sample(pool, init):
        seen[n] = goals[n]
    while len(seen) < min(budget, len(pool)):
        best = min(seen, key=seen.get)
        cands = [n for n in pool if n not in seen]
        cands.sort(key=lambda n: dist(best, n))
        seen[cands[0]] = goals[cands[0]]
    pick = min(seen, key=seen.get)
    return pick, seen


def rank_of(v, allv):
    return len({x for x in allv if x < v})


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi, feats, goals = prepare(header, rows)
    pool = sorted(goals)
    if len(sys.argv) > 2:
        sel = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        sel = [n for n in sel if n in goals]
        if sel:
            pool = sorted(set(sel))
    dist = make_dist(rows, feats)
    pick, seen = picker(pool, goals, dist)
    rng = random.Random(12345)
    rnd = rng.sample(pool, min(12, len(pool)))
    rnd_best = min(rnd, key=lambda n: goals[n])
    best = min(goals, key=goals.get)

    pv, rv, bv = goals[pick], goals[rnd_best], goals[best]
    allv = [pv, rv, bv]
    ranks = {"picker": rank_of(pv, allv), "random": rank_of(rv, allv),
             "best": rank_of(bv, allv)}

    print("Goal: %s (lower is better)" % header[gi])
    print("My picker (looked at %d configs): row %d, bill %.6g" % (len(seen), pick, pv))
    print("12 random configs: best is row %d, bill %.6g" % (rnd_best, rv))
    print("Cheapest config ever seen: row %d, bill %.6g" % (best, bv))
    if pv <= bv:
        print("My pick matches the cheapest config.")
    else:
        print("My pick is %.1f%% above the cheapest." % (100 * (pv - bv) / abs(bv) if bv else 0))
    if pv < rv:
        print("My pick beats the random set.")
    elif pv == rv:
        print("My pick ties the random set.")
    else:
        print("The random set beat my pick this time.")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
