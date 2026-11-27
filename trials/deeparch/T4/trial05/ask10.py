import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL
from ask7 import choose, BUDGET


def rank_values(vals, tol=1e-9):
    order = sorted(vals.items(), key=lambda t: t[1])
    ranks = {}
    r = -1
    last = None
    for k, v in order:
        if last is None or abs(v - last) > tol * max(1.0, abs(last)):
            r += 1
            last = v
        ranks[k] = r
    return ranks


def run(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    actual = {}
    for i, r in enumerate(rows):
        v = to_float(r[gi]) if gi < len(r) else None
        if v is not None:
            actual[i] = v
    if not actual:
        print("No rows with a bill.")
        return None
    out = choose(path)
    picks = out[1] if len(out) > 3 else []
    labelled = out[0] if len(out) > 3 else []
    picks = [i for i in picks if i in actual][:BUDGET]
    rng = np.random.default_rng(0)
    pool = sorted(actual)
    rnd = [int(i) for i in rng.choice(pool, size=min(BUDGET, len(pool)), replace=False)]
    best_row = min(actual, key=lambda i: actual[i])

    if picks:
        pick = min(picks, key=lambda i: actual[i])
        pv = actual[pick]
    else:
        pick, pv = None, float("inf")
    rv = min(actual[i] for i in rnd)
    bv = actual[best_row]
    med = float(np.median(list(actual.values())))

    print(f"Median bill over all rows: {med:.4g}")
    print(f"Picker (looked at {len(labelled)} bills): rows {picks}; cheapest of its twelve is row {pick} at {pv:.4g}")
    print(f"Random twelve: rows {rnd}; cheapest is {rv:.4g}")
    print(f"Cheapest config ever seen: row {best_row} at {bv:.4g}")
    ranks = rank_values({"picker": pv, "random": rv, "best": bv})
    print(f"Ranks (0 = best, ties share): {ranks}")
    return {"ranks": ranks, "pick": pick}


def main():
    res = run(sys.argv[1])
    if res is None:
        res = {"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
