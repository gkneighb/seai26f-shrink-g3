import sys
import json

import numpy as np

from ask1 import load
from ask2 import goal_value, GOAL
from ask7 import choose, BUDGET


def compare(path, subset=None):
    header, rows = load(path)
    gi = header.index(GOAL)
    valid = [i for i, r in enumerate(rows) if r and not all(c.strip() == "" for c in r)]
    if subset:
        s = set(subset)
        valid = [i for i in valid if i in s]
    goals = {i: goal_value(rows[i], gi) for i in valid}
    lab = [i for i in valid if goals[i] is not None]
    if not lab:
        print("No rows with a bill.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return

    _, picks = choose(path, subset)
    known = [i for i in picks if goals.get(i) is not None]
    pick = known[0] if known else picks[0]
    pv = goals[pick] if goals.get(pick) is not None else float(np.median([goals[i] for i in lab]))

    best_row = min(lab, key=lambda i: goals[i])
    bv = goals[best_row]

    rng = np.random.default_rng(0)
    k = min(BUDGET, len(lab))
    vals = np.array([goals[i] for i in lab])
    dist = np.array([vals[rng.choice(len(lab), k, replace=False)].min() for _ in range(2000)])
    q25, q50, q75 = np.quantile(dist, [0.25, 0.5, 0.75])
    rows_rand = rng.choice(len(lab), k, replace=False)
    rand_pick = lab[int(rows_rand[int(np.argmin(vals[rows_rand]))])]
    rv = goals[rand_pick]

    def close(a, b):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))

    tie_pb = close(pv, bv)
    tie_pr = q25 <= pv <= q75
    tie_rb = q25 <= bv <= q75 or close(q50, bv)

    items = {"best": bv, "picker": pv, "random": float(q50)}
    order = sorted(items, key=lambda n: (items[n], n != "best"))
    ties = {frozenset(("picker", "best")): tie_pb,
            frozenset(("picker", "random")): tie_pr,
            frozenset(("random", "best")): tie_rb}
    ranks = {}
    rank = 0
    group_first = None
    for n in order:
        if group_first is None:
            ranks[n] = 0
            group_first = n
        elif ties[frozenset((n, group_first))]:
            ranks[n] = rank
        else:
            rank += 1
            ranks[n] = rank
            group_first = n

    print(f"Picker (looked at <= {BUDGET} bills) chose row {pick}: bill {pv:.4g}")
    print(f"Random {k} configs: best of one draw is row {rand_pick} with bill {rv:.4g}; "
          f"over many draws the best-of-{k} bill has median {q50:.4g} "
          f"(middle half {q25:.4g} to {q75:.4g})")
    print(f"Cheapest config ever seen: row {best_row}, bill {bv:.4g}")
    for n in ("picker", "random", "best"):
        print(f"  {n}: rank {ranks[n]}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


def main(path, subset=None):
    compare(path, subset)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    sub = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(sys.argv[1], sub)
