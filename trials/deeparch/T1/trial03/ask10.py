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


def parse_goal(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def similarity(a, b, cols):
    return sum(1 for c in cols if a[c] == b[c])


def pick_rows(rows, goal_idx, feat_cols, pool, budget=12, seed=1):
    rng = random.Random(seed)
    evaluated = {}
    first = rng.sample(pool, min(budget // 2, len(pool)))
    for i in first:
        evaluated[i] = parse_goal(rows[i][goal_idx])
    while len(evaluated) < min(budget, len(pool)):
        valid = {i: g for i, g in evaluated.items() if g is not None}
        remaining = [i for i in pool if i not in evaluated]
        if not remaining:
            break
        if valid:
            best = min(valid, key=valid.get)
            # nearest neighbour (by matching settings) of best-so-far
            nxt = max(remaining, key=lambda i: (similarity(rows[i], rows[best], feat_cols), rng.random()))
        else:
            nxt = rng.choice(remaining)
        evaluated[nxt] = parse_goal(rows[nxt][goal_idx])
    valid = {i: g for i, g in evaluated.items() if g is not None}
    best = min(valid, key=valid.get)
    return best, valid[best], len(evaluated)


def dense_ranks(values):
    distinct = sorted(set(values.values()))
    return {k: distinct.index(v) for k, v in values.items()}


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal_idx = header.index("Aws-theano-")
    feat_cols = [i for i, h in enumerate(header) if i != goal_idx and h[:1].islower() and not h.endswith("X")]

    allowed = None
    if len(sys.argv) > 2:
        allowed = set(int(x) for x in sys.argv[2:])
    pool = [i for i, r in enumerate(rows)
            if parse_goal(r[goal_idx]) is not None and (allowed is None or i in allowed)]
    if not pool:
        print("No usable rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return

    pick, pick_val, used = pick_rows(rows, goal_idx, feat_cols, pool)

    rng = random.Random(987654)
    rand_rows = rng.sample(pool, min(12, len(pool)))
    rand_best_row = min(rand_rows, key=lambda i: parse_goal(rows[i][goal_idx]))
    rand_val = parse_goal(rows[rand_best_row][goal_idx])

    best_row = min(pool, key=lambda i: parse_goal(rows[i][goal_idx]))
    best_val = parse_goal(rows[best_row][goal_idx])

    ranks = dense_ranks({"picker": pick_val, "random": rand_val, "best": best_val})

    print("Training bill (lower is better), %d candidate configs." % len(pool))
    print("My picker (looked at %d configs): row %d, bill %.6g" % (used, pick, pick_val))
    print("12 random configs, best of them: row %d, bill %.6g" % (rand_best_row, rand_val))
    print("Cheapest config ever seen: row %d, bill %.6g" % (best_row, best_val))
    if pick_val <= rand_val:
        print("My pick is at least as cheap as the best of 12 random configs.")
    else:
        print("The best of 12 random configs was cheaper than my pick.")
    gap = pick_val - best_val
    print("My pick is %.6g above the cheapest config." % gap)

    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
