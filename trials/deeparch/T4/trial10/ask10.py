import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL
from ask7 import select, BUDGET


def rank_values(vals, tol=1e-9):
    order = sorted(set(round(v / tol) * tol if tol else v for v in vals.values()))
    out = {}
    for k, v in vals.items():
        out[k] = sum(1 for o in order if o < v - tol * 2)
    # dense ranking: count distinct lower values
    res = {}
    for k, v in vals.items():
        lower = []
        for o in vals.values():
            if o < v - 1e-9 and all(abs(o - l) > 1e-9 for l in lower):
                lower.append(o)
        res[k] = len(lower)
    return res


def evaluate(header, rows, trials=1000):
    g = header.index(GOAL)
    y = {i: to_float(r[g]) for i, r in enumerate(rows) if len(r) > g}
    y = {i: v for i, v in y.items() if v is not None}
    labelled, picks, est, labels = select(header, rows, BUDGET)
    known_picks = [i for i in picks if i in y]
    pick = known_picks[0] if known_picks else picks[0]
    pick_val = y.get(pick, float("inf"))

    ids = list(y.keys())
    vals = np.array([y[i] for i in ids])
    rng = np.random.RandomState(0)
    k = min(BUDGET, len(ids))
    bests = [vals[rng.choice(len(ids), k, replace=False)].min()
             for _ in range(trials)]
    rand_val = float(np.median(bests))
    best_row = ids[int(np.argmin(vals))]
    best_val = float(vals.min())
    return pick, pick_val, rand_val, best_row, best_val, picks, labelled


def main():
    header, rows = load(sys.argv[1])
    pick, pv, rv, br, bv, picks, labelled = evaluate(header, rows)
    print("Rows whose bill the picker looked up:", labelled)
    print(f"Picker's twelve: {picks}")
    print(f"Picker's choice: row {pick}, true bill {pv:.4f}")
    print(f"Twelve random configs: typical (median) bill of the cheapest of them {rv:.4f}")
    print(f"Cheapest config ever seen: row {br}, bill {bv:.4f}")
    ranks = rank_values({"picker": pv, "random": rv, "best": bv})
    print("Ranks (0 = best, ties share):", ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
