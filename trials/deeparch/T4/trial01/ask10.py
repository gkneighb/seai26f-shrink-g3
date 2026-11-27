import sys
import json
import random

import numpy as np

from ask1 import load
from ask2 import parse_float, GOAL
from ask7 import select


def dense_ranks(vals, tol=1e-12):
    order = sorted(vals, key=lambda k: vals[k])
    ranks = {}
    r = -1
    prev = None
    for k in order:
        v = vals[k]
        if prev is None or abs(v - prev) > tol * max(1.0, abs(prev)):
            r += 1
            prev = v
        ranks[k] = r
    return ranks


def analyse(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    ys = {}
    for i, r in enumerate(rows):
        y = parse_float(r[gi]) if len(r) > gi else None
        if y is not None:
            ys[i] = y
    if not ys:
        return None

    picks, labelled, scores, known = select(path)
    if known:
        pick = min(known, key=lambda i: known[i])
    else:
        pick = picks[0]
    pick_val = ys.get(pick, scores.get(pick))

    rng = random.Random(0)
    pool = sorted(ys)
    rand_rows = rng.sample(pool, min(12, len(pool)))
    rand_best = min(rand_rows, key=lambda i: ys[i])
    rand_val = ys[rand_best]

    best_row = min(ys, key=lambda i: ys[i])
    best_val = ys[best_row]

    ranks = dense_ranks({"picker": pick_val, "random": rand_val, "best": best_val})

    print(f"Picker (looked at {len(labelled)} rows): row {pick}, bill {pick_val:.4g}")
    print(f"Random 12 rows: cheapest is row {rand_best}, bill {rand_val:.4g}")
    print(f"Cheapest config ever seen: row {best_row}, bill {best_val:.4g}")
    print(f"Ranks (0 = best, ties share): {ranks}")
    return {"ranks": ranks, "pick": int(pick)}


def main():
    res = analyse(sys.argv[1])
    if res is None:
        res = {"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
