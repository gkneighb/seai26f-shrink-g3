import csv
import json
import random
import statistics
import sys
import math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [[c.strip() for c in r] for r in rd if r]
    return header, rows


def num(x):
    try:
        return float(x)
    except Exception:
        return None


def analyse(header, rows, allowed):
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    ignore = {i for i, h in enumerate(header) if h[-1] == "X"}
    feats = [i for i, h in enumerate(header)
             if i not in ignore and i not in goals]
    valid = []
    for r in allowed:
        row = rows[r]
        if all(i < len(row) and num(row[i]) is not None for i in goals):
            valid.append(r)
    lo, hi = {}, {}
    for g in goals:
        vals = [num(rows[r][g]) for r in valid]
        lo[g], hi[g] = min(vals), max(vals)
    score = {}
    for r in valid:
        s = 0.0
        for g in goals:
            v = num(rows[r][g])
            rng = hi[g] - lo[g] or 1.0
            n = (v - lo[g]) / rng
            if header[g][-1] == "+":
                n = 1 - n
            s += n * n
        score[r] = math.sqrt(s / len(goals))
    return goals, feats, valid, score


def distance(header, rows, feats, rng_, a, b):
    d = 0.0
    for i in feats:
        x = rows[a][i] if i < len(rows[a]) else "?"
        y = rows[b][i] if i < len(rows[b]) else "?"
        if x == "?" or y == "?":
            d += 1
            continue
        fx, fy = num(x), num(y)
        if fx is not None and fy is not None and i in rng_:
            lo, hi = rng_[i]
            d += ((fx - fy) / ((hi - lo) or 1.0)) ** 2
        else:
            d += 0 if x == y else 1
    return d


def picker(header, rows, feats, valid, score, rnd):
    budget = min(12, len(valid))
    rng_ = {}
    for i in feats:
        vals = [num(rows[r][i]) for r in valid
                if i < len(rows[r]) and num(rows[r][i]) is not None]
        if vals:
            rng_[i] = (min(vals), max(vals))
    seen = rnd.sample(valid, min(8, budget))
    best = min(seen, key=lambda r: score[r])
    rest = [r for r in valid if r not in seen]
    rest.sort(key=lambda r: distance(header, rows, feats, rng_, best, r))
    seen += rest[:budget - len(seen)]
    return min(seen, key=lambda r: score[r]), seen


def main():
    path = sys.argv[1]
    header, rows = load(path)
    if len(sys.argv) > 2:
        allowed = [int(a) for a in sys.argv[2:] if a.isdigit() and int(a) < len(rows)]
    else:
        allowed = list(range(len(rows)))
    goals, feats, valid, score = analyse(header, rows, allowed)
    rnd = random.Random(1)
    pick, seen = picker(header, rows, feats, valid, score, rnd)
    k = min(12, len(valid))
    trials = [min(score[r] for r in rnd.sample(valid, k)) for _ in range(200)]
    rand_score = statistics.median(trials)
    best_row = min(valid, key=lambda r: score[r])
    best_score = score[best_row]
    sd = statistics.pstdev(score.values()) or 1.0
    eps = 0.05 * sd
    vals = {"picker": score[pick], "random": rand_score, "best": best_score}
    order = sorted(vals, key=lambda k_: vals[k_])
    ranks = {}
    rank = 0
    group_start = vals[order[0]]
    for n, name in enumerate(order):
        if n and vals[name] - group_start > eps:
            rank += 1
            group_start = vals[name]
        ranks[name] = rank

    print("Goals (all scored on 0-1 scale, distance from ideal; lower is better):")
    print(" ", ", ".join(header[g] for g in goals))
    print(f"Candidate rows considered: {len(valid)}")
    print(f"Picker looked at rows: {sorted(seen)}")
    print(f"Picker chose row {pick}: score {score[pick]:.4f}")
    print(f"12 random rows (median of 200 draws, best of each draw): {rand_score:.4f}")
    print(f"True best row {best_row}: score {best_score:.4f}")
    print(f"Tie tolerance: {eps:.4f}")
    for name in order:
        print(f"  rank {ranks[name]}: {name} ({vals[name]:.4f})")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
