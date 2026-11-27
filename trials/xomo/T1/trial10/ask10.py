import csv
import json
import random
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def goal_columns(header):
    cols = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            cols.append((i, h[-1]))
    return cols


def build_scores(header, data, allowed):
    goals = goal_columns(header)
    vals = {}
    for n, r in enumerate(data):
        if allowed is not None and n not in allowed:
            continue
        try:
            v = []
            for i, d in goals:
                x = r[i]
                if x == "?" or x == "":
                    raise ValueError
                v.append(float(x))
            vals[n] = v
        except (ValueError, IndexError):
            continue
    if not vals:
        return {}, goals
    k = len(goals)
    lo = [min(v[j] for v in vals.values()) for j in range(k)]
    hi = [max(v[j] for v in vals.values()) for j in range(k)]
    scores = {}
    for n, v in vals.items():
        s = 0.0
        for j in range(k):
            span = hi[j] - lo[j]
            z = (v[j] - lo[j]) / span if span > 0 else 0.0
            if goals[j][1] == "+":
                z = 1 - z
            s += z * z
        scores[n] = (s / k) ** 0.5
    return scores, goals


def main():
    path = sys.argv[1]
    allowed = None
    if len(sys.argv) > 2:
        allowed = set(int(a) for a in sys.argv[2:])
    header, data = load(path)
    scores, goals = build_scores(header, data, allowed)
    rng = random.Random(1)
    ids = sorted(scores)

    # picker: look at goals of 12 rows, choose best
    looked = rng.sample(ids, min(12, len(ids)))
    pick = min(looked, key=lambda n: scores[n])
    picker = scores[pick]

    # random: 12 rows picked blindly; expected score = mean of those
    rnd = rng.sample(ids, min(12, len(ids)))
    rand = sum(scores[n] for n in rnd) / len(rnd)

    best_row = min(ids, key=lambda n: scores[n])
    best = scores[best_row]

    eps = 0.02
    vals = {"picker": picker, "random": rand, "best": best}
    order = sorted(vals.values())
    levels = []
    for v in order:
        if not levels or v - levels[-1] > eps:
            levels.append(v)
    ranks = {}
    for k, v in vals.items():
        # rank = index of first level within eps
        r = 0
        for i, l in enumerate(levels):
            if abs(v - l) <= eps or v >= l:
                r = i
        ranks[k] = r
    # recompute robustly: level index of the closest level at or below v+eps
    for k, v in vals.items():
        cand = [i for i, l in enumerate(levels) if l <= v + 1e-12]
        ranks[k] = cand[-1] if cand else 0

    print("Goals (normalised, lower is better):", ", ".join(header[i] for i, _ in goals))
    print("Score = root-mean-square of normalised goals (0 best, 1 worst)")
    print("Picker (best of 12 looked at, row %d): %.4f" % (pick, picker))
    print("12 random rows (mean score): %.4f" % rand)
    print("Best row in set (row %d): %.4f" % (best_row, best))
    print("Ranks (0 best, ties shared):", ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
