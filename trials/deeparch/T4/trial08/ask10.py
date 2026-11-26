import sys
import json

import numpy as np

from ask1 import load
from ask2 import parse_float
from ask7 import select

GOAL = "Aws-theano-"
N_RANDOM = 12


def true_values(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    vals = {}
    for i, r in enumerate(rows):
        v = parse_float(r[gi]) if gi < len(r) else None
        if v is not None:
            vals[i] = v
    return vals, len(rows)


def rank_of(value, all_values, tol=1e-9):
    return sum(1 for o in all_values
               if o < value - tol * max(1.0, abs(value)))


def main():
    path = sys.argv[1]
    vals, n = true_values(path)
    labelled, picks, _, _ = select(path)
    pick = int(picks[0])
    pick_val = vals.get(pick, float("inf"))

    rng = np.random.default_rng(0)
    rand_rows = [int(i) for i in rng.choice(n, size=min(N_RANDOM, n), replace=False)]
    rand_known = [vals[i] for i in rand_rows if i in vals]
    rand_val = min(rand_known) if rand_known else float("inf")

    best_row = min(vals, key=lambda i: vals[i])
    best_val = vals[best_row]

    scores = {"picker": pick_val, "random": rand_val, "best": best_val}
    allv = list(scores.values())
    ranks = {k: int(rank_of(v, allv)) for k, v in scores.items()}

    print("Comparison of ways to choose a config (lower bill is better):")
    print(f"  Our picker (looked at {len(labelled)} rows): row {pick}, bill {pick_val:.4f}")
    print(f"  Best of {len(rand_rows)} random configs: bill {rand_val:.4f}")
    print(f"  Cheapest config ever seen: row {best_row}, bill {best_val:.4f}")
    print(f"Ranks (0 is best): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
