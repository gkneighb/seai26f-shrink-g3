import csv
import json
import math
import random
import sys

EPS = 0.01


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def roles(header):
    goals, inputs = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append(i)
        else:
            inputs.append(i)
    return goals, inputs


def num(v):
    try:
        return float(v)
    except ValueError:
        return None


def build_scores(header, data, goals, pool):
    cols = {}
    for g in goals:
        vals = [num(data[r][g]) for r in pool]
        vals = [v for v in vals if v is not None]
        cols[g] = (min(vals), max(vals))
    scores = {}
    for r in pool:
        s, ok = 0.0, True
        for g in goals:
            v = num(data[r][g])
            if v is None:
                ok = False
                break
            lo, hi = cols[g]
            n = (v - lo) / (hi - lo) if hi > lo else 0.0
            if header[g].endswith("+"):
                n = 1 - n
            s += n * n
        if ok:
            scores[r] = math.sqrt(s / len(goals))
    return scores


def distance_fn(header, data, inputs, pool):
    rng = {}
    for i in inputs:
        vals = [num(data[r][i]) for r in pool]
        vals = [v for v in vals if v is not None]
        if vals and header[i][:1].isupper():
            rng[i] = (min(vals), max(vals))

    def dist(a, b):
        d = 0.0
        for i in inputs:
            x, y = data[a][i], data[b][i]
            if x == "?" or y == "?":
                d += 1
            elif i in rng:
                lo, hi = rng[i]
                xv, yv = num(x), num(y)
                if xv is None or yv is None or hi <= lo:
                    d += 0 if x == y else 1
                else:
                    d += ((xv - yv) / (hi - lo)) ** 2
            else:
                d += 0 if x == y else 1
        return d
    return dist


def pick(header, data, goals, inputs, scores, budget=12, seed=1):
    rnd = random.Random(seed)
    cand = sorted(scores)
    if len(cand) <= budget:
        return min(cand, key=lambda r: scores[r])
    first = rnd.sample(cand, 8)
    seen = set(first)
    best = min(first, key=lambda r: scores[r])
    dist = distance_fn(header, data, inputs, cand)
    others = sorted((r for r in cand if r not in seen), key=lambda r: dist(best, r))
    for r in others[:budget - 8]:
        seen.add(r)
    return min(seen, key=lambda r: scores[r])


def random_pick(scores, budget=12, seed=2024):
    rnd = random.Random(seed)
    cand = sorted(scores)
    s = rnd.sample(cand, min(budget, len(cand)))
    return min(s, key=lambda r: scores[r])


def rank(named):
    order = sorted(named.items(), key=lambda kv: kv[1])
    out, r, prev = {}, -1, None
    for k, v in order:
        if prev is None or v - prev > EPS:
            r += 1
            prev = v
        out[k] = r
    return out


def main():
    path = sys.argv[1]
    header, data = load(path)
    goals, inputs = roles(header)
    pool = list(range(len(data)))
    if len(sys.argv) > 2:
        sel = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        sel = [r for r in sel if 0 <= r < len(data)]
        if sel:
            pool = sel
    scores = build_scores(header, data, goals, pool)
    p = pick(header, data, goals, inputs, scores)
    rr = random_pick(scores)
    b = min(scores, key=lambda r: scores[r])
    named = {"picker": scores[p], "random": scores[rr], "best": scores[b]}
    ranks = rank(named)
    print("Score = normalised distance to the ideal over goals (0 is best, lower is better).")
    print("Rows considered: %d" % len(scores))
    for name, row in (("picker", p), ("random", rr), ("best", b)):
        print("%-7s row %-5d score %.4f rank %d" % (name, row, scores[row], ranks[name]))
        print("        " + ", ".join("%s=%s" % (header[g], data[row][g]) for g in goals))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": p}))


if __name__ == "__main__":
    main()
