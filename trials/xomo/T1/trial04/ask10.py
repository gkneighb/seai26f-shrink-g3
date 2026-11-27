import csv
import json
import math
import random
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def goal_columns(header):
    cols = []
    for i, h in enumerate(header):
        if h and h[-1] in "+-":
            cols.append((i, 1 if h[-1] == "+" else -1))
    return cols


def build(header, rows):
    gcols = goal_columns(header)
    data = {}
    for n, r in enumerate(rows):
        vals = []
        ok = True
        for i, d in gcols:
            if i >= len(r) or r[i].strip() in ("?", ""):
                ok = False
                break
            try:
                vals.append(float(r[i]))
            except ValueError:
                ok = False
                break
        if ok:
            data[n] = vals
    return gcols, data


def make_scorer(gcols, data, pool):
    k = len(gcols)
    lo = [min(data[n][j] for n in pool) for j in range(k)]
    hi = [max(data[n][j] for n in pool) for j in range(k)]

    def score(n):
        s = 0.0
        for j, (_, d) in enumerate(gcols):
            span = hi[j] - lo[j]
            x = (data[n][j] - lo[j]) / span if span > 0 else 0.0
            if d > 0:
                x = 1 - x
            s += x * x
        return math.sqrt(s / k)  # distance to ideal, 0 is best

    return score


def choose(pool, score, seed, budget=12):
    rng = random.Random(seed)
    looked = rng.sample(pool, min(budget, len(pool)))
    best = min(looked, key=lambda n: (score(n), n))
    return best, looked


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    gcols, data = build(header, rows)
    pool = sorted(data)
    if len(sys.argv) > 2:
        try:
            req = {int(a) for a in sys.argv[2:]}
            sub = [n for n in pool if n in req]
            if sub:
                pool = sub
        except ValueError:
            pass
    if not pool:
        print("no usable rows")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return
    score = make_scorer(gcols, data, pool)

    pick, looked_p = choose(pool, score, seed=2024)
    rpick, looked_r = choose(pool, score, seed=777)
    best = min(pool, key=lambda n: (score(n), n))

    sc = {"picker": score(pick), "random": score(rpick), "best": score(best)}
    distinct = sorted({round(v, 12) for v in sc.values()})
    ranks = {k: distinct.index(round(v, 12)) for k, v in sc.items()}

    names = [header[i] for i, _ in gcols]
    print("Comparison over %d candidate rows (score = normalised distance to ideal, 0 best)" % len(pool))
    print("Goals: " + ", ".join(header[i] for i, _ in gcols))
    for label, n in (("picker (12 looked at)", pick), ("random (best of 12 random)", rpick), ("true best of all rows", best)):
        key = {"picker (12 looked at)": "picker", "random (best of 12 random)": "random", "true best of all rows": "best"}[label]
        vals = ", ".join("%s=%g" % (nm, v) for nm, v in zip(names, data[n]))
        print("%-28s row %-5d score %.4f rank %d  %s" % (label, n, sc[key], ranks[key], vals))
    print("Rank 0 is best; equal scores share a rank.")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
