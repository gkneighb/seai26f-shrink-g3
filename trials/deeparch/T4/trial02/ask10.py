import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL
from ask7 import select, BUDGET


def run(header, rows):
    goal = header.index(GOAL)
    y = {}
    for i, r in enumerate(rows):
        v = to_float(r[goal]) if len(r) > goal else None
        if v is not None:
            y[i] = v
    res = select(header, rows)
    picks = res[1] if len(res) > 3 else []
    pick = None
    for i in picks:
        if i in y:
            pick = i
            break
    if pick is None and y:
        pick = min(y, key=lambda k: y[k])
    known = sorted(y)
    rng = np.random.RandomState(0)
    k = min(BUDGET, len(known))
    rand = [int(i) for i in rng.choice(known, size=k, replace=False)]
    rbest = min(rand, key=lambda i: y[i])
    best = min(known, key=lambda i: y[i])
    vals = {"picker": y[pick], "random": y[rbest], "best": y[best]}
    tol = 0.01 * float(np.std(list(y.values()))) + 1e-12
    order = sorted(vals.values())
    levels = []
    for v in order:
        if not levels or v - levels[-1] > tol:
            levels.append(v)
    ranks = {}
    for name, v in vals.items():
        ranks[name] = int(min(range(len(levels)), key=lambda j: abs(levels[j] - v)))
    return ranks, pick, picks, rand, rbest, best, y


def main():
    header, rows = load(sys.argv[1])
    ranks, pick, picks, rand, rbest, best, y = run(header, rows)
    print("Picker's twelve (rows): %s" % picks)
    print("Picker's top choice: row %d, bill %.4f" % (pick, y[pick]))
    print("Random twelve (rows): %s" % rand)
    print("Best of the random twelve: row %d, bill %.4f" % (rbest, y[rbest]))
    print("Cheapest config ever seen: row %d, bill %.4f" % (best, y[best]))
    print("Ranks (0 = best, ties shared): %s" % ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
