import sys
import json
import random

from ask1 import load, num
from ask7 import pick


def goal_value(row, gidx):
    t = 0.0
    for i in gidx:
        v = num(row[i]) if i < len(row) and row[i] != "?" else None
        if v is not None:
            t += v
    return t


def compare(header, rows, k=12, seed=0):
    gidx = [i for i, h in enumerate(header) if h.endswith("+")]
    vals = [goal_value(r, gidx) for r in rows]
    picks, _ = pick(header, rows, k)
    picks = picks[:k]
    # Look at the goals of at most k rows: only the heuristic's shortlist.
    chosen = max(picks, key=lambda i: (vals[i], -i)) if picks else None
    rng = random.Random(seed)
    rand = rng.sample(range(len(rows)), min(k, len(rows)))
    rand_best = max(rand, key=lambda i: (vals[i], -i))
    true_best = max(range(len(rows)), key=lambda i: (vals[i], -i))
    scores = {"picker": vals[chosen], "random": vals[rand_best],
              "best": vals[true_best]}
    distinct = sorted(set(scores.values()), reverse=True)
    ranks = {n: distinct.index(v) for n, v in scores.items()}
    return chosen, rand_best, true_best, scores, ranks


def main():
    header, rows = load(sys.argv[1])
    chosen, rb, tb, scores, ranks = compare(header, rows)
    print(f"Picker: best of the 12 heuristic picks is row {chosen} (goal sum {scores['picker']:.0f})")
    print(f"Random 12: best row {rb} (goal sum {scores['random']:.0f})")
    print(f"Best in codebase: row {tb} (goal sum {scores['best']:.0f})")
    print("Ranks (0 is best, ties share a rank): " + json.dumps(ranks))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": chosen}))


if __name__ == "__main__":
    main()
