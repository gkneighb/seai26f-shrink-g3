import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL
from ask7 import select


def truth(header, rows):
    gi = header.index(GOAL)
    out = {}
    for i, r in enumerate(rows):
        if len(r) > gi:
            v = to_float(r[gi])
            if v is not None:
                out[i] = v
    return out


def compare(header, rows, seed=0, draws=500):
    tr = truth(header, rows)
    labelled, picks, est, known = select(header, rows)
    valid = sorted(tr)
    if not valid:
        return None
    cand = [i for i in picks if i in tr]
    if not cand:
        cand = valid[:1]
    # choose by what the picker knows: actual if looked at, else estimate
    pick = min(cand, key=lambda i: known[i] if i in known else est[i])
    picker_val = min(tr[i] for i in cand)
    rng = np.random.RandomState(seed)
    k = min(12, len(valid))
    mins = []
    for _ in range(draws):
        s = rng.choice(valid, size=k, replace=False)
        mins.append(min(tr[int(i)] for i in s))
    random_val = float(np.median(mins))
    best_val = min(tr.values())
    return pick, picker_val, random_val, best_val, len(labelled), cand


def rank(vals):
    scale = (max(vals.values()) - min(vals.values())) or 1.0
    tol = 1e-9 * max(scale, 1.0)
    return {k: sum(1 for o in vals.values() if o < v - tol)
            for k, v in vals.items()}


def main():
    path = sys.argv[1]
    header, rows = load(path)
    res = compare(header, rows)
    if res is None:
        print("No runs with a bill.")
        print("RESULT " + json.dumps(
            {"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    pick, pv, rv, bv, nl, cand = res
    ranks = rank({"picker": pv, "random": rv, "best": bv})
    print(f"Picker looked at the bill of {nl} rows and recommended "
          f"{len(cand)} runs.")
    print(f"Best bill among picker's twelve: {pv:.4f}")
    print(f"Best bill among twelve random configs (median of draws): {rv:.4f}")
    print(f"Cheapest config ever seen: {bv:.4f}")
    print(f"Chosen row: {pick}")
    print(f"Ranks (0 best): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
