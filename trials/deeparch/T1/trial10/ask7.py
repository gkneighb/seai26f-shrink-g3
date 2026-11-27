import csv
import json
import math
import random
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(s):
    try:
        return float(s)
    except ValueError:
        return None


def build(header, rows):
    gi = len(header) - 1
    for i, h in enumerate(header):
        if h.strip().endswith("-"):
            gi = i
    feat = [i for i, h in enumerate(header)
            if i != gi and not h.strip().endswith("X")]
    cols = {i: [to_float(r[i]) if i < len(r) else None for r in rows] for i in feat}
    X = [[0.0] * len(feat) for _ in rows]
    for j, i in enumerate(feat):
        vals = [v for v in cols[i] if v is not None]
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals)) or 1.0
        for k, v in enumerate(cols[i]):
            X[k][j] = ((mean if v is None else v) - mean) / sd
    goal = [to_float(r[gi]) if gi < len(r) else None for r in rows]
    return X, goal


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def select(X, goal, budget=12):
    rnd = random.Random(0)
    cand = [i for i in range(len(X)) if goal[i] is not None]
    if not cand:
        return [], {}
    budget = min(budget, len(cand))
    n0 = min(5, budget)
    labelled = [rnd.choice(cand)]
    while len(labelled) < n0:
        best = max((i for i in cand if i not in labelled),
                   key=lambda i: min(dist(X[i], X[l]) for l in labelled))
        labelled.append(best)
    while len(labelled) < budget:
        ys = [goal[l] for l in labelled]
        m = sum(ys) / len(ys)
        sd = math.sqrt(sum((y - m) ** 2 for y in ys) / len(ys)) or 1.0
        best, bs = None, None
        for i in cand:
            if i in labelled:
                continue
            ds = sorted((dist(X[i], X[l]), goal[l]) for l in labelled)[:3]
            w = [1.0 / (d + 1e-6) for d, _ in ds]
            pred = sum(wi * y for wi, (_, y) in zip(w, ds)) / sum(w)
            score = pred - 0.5 * sd * ds[0][0]
            if bs is None or score < bs:
                best, bs = i, score
        labelled.append(best)
    return labelled, {i: goal[i] for i in labelled}


def main():
    header, rows = load(sys.argv[1])
    X, goal = build(header, rows)
    labelled, known = select(X, goal)
    picks = sorted(labelled, key=lambda i: known[i])
    print("Twelve runs to train (cheapest observed bill first):")
    for i in picks:
        print(f"  row {i}: bill {known[i]}")
    if picks:
        print(f"Cheapest setup found: row {picks[0]} with bill {known[picks[0]]}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
