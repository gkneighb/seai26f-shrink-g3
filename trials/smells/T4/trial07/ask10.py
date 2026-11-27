import sys
import json

import numpy as np

from ask1 import load
from ask7 import choose, goal_val
from ask2 import GOALS


def dense_ranks(vals):
    # vals: dict name -> value (higher better); ties share a rank, rank 0 best
    distinct = sorted(set(vals.values()), reverse=True)
    return {k: distinct.index(v) for k, v in vals.items()}


def compare(header, rows, seed=0):
    idx = {h: i for i, h in enumerate(header)}
    goals = [g for g in GOALS if g in idx]
    n = len(rows)
    truth = np.array([goal_val(r, idx, goals) for r in rows])
    labelled, picks, _ = choose(header, rows)
    k = min(12, n)
    rng = np.random.default_rng(seed)
    rand = [int(i) for i in rng.choice(n, size=k, replace=False)]
    picker_val = max(truth[i] for i in picks) if picks else 0.0
    random_val = max(truth[i] for i in rand) if rand else 0.0
    best_row = int(np.argmax(truth))
    best_val = float(truth[best_row])
    # expected random result for context
    trials = [max(truth[rng.choice(n, size=k, replace=False)]) for _ in range(500)]
    pick = max(picks, key=lambda i: (truth[i], -picks.index(i))) if picks else 0
    vals = {"picker": float(picker_val), "random": float(random_val), "best": best_val}
    return vals, dense_ranks(vals), picks, rand, best_row, float(np.mean(trials)), int(pick), len(labelled)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    vals, ranks, picks, rand, best_row, rexp, pick, nl = compare(header, rows)
    print(f"Picker (looked at labels of {nl} rows) chose: {picks}")
    print(f"Random twelve: {rand}")
    print(f"True best row in codebase: {best_row}")
    print(f"Best goal score (0-2) in the set: picker={vals['picker']:.0f}, "
          f"random={vals['random']:.0f} (average over many random draws {rexp:.2f}), "
          f"best={vals['best']:.0f}")
    print("Rank (0 is best, ties share a rank): " + json.dumps(ranks))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
