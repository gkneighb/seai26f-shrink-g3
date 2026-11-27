import sys
import json
import random

from ask1 import load, to_num
from ask7 import heuristic


def row_value(row, goals):
    s = 0.0
    for g in goals:
        v = to_num(row[g]) if g < len(row) else None
        if v:
            s += v
    return s


def dense_ranks(vals):
    # rank 0 is best; equal values share a rank
    return {k: len([u for u in set(vals.values()) if u > v]) for k, v in vals.items()}


def main():
    header, rows = load(sys.argv[1])
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    n = len(rows)
    if n == 0:
        print("No data.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    sc = heuristic(header, rows)
    order = sorted(range(n), key=lambda k: (-sc[k], k))
    looked = order[:12]  # goals inspected for at most 12 rows
    pick = max(looked, key=lambda k: (row_value(rows[k], goals), sc[k], -k))
    pv = row_value(rows[pick], goals)

    rng = random.Random(1)
    rand = rng.sample(range(n), min(12, n))
    rbest = max(rand, key=lambda k: (row_value(rows[k], goals), -k))
    rv = row_value(rows[rbest], goals)

    allv = [row_value(r, goals) for r in rows]
    bk = max(range(n), key=lambda k: (allv[k], -k))
    bv = allv[bk]

    ranks = dense_ranks({"picker": pv, "random": rv, "best": bv})
    print(f"Picker's choice: row {pick} (smell flags={pv:.0f}) from 12 heuristically chosen rows")
    print(f"Random 12 rows: best is row {rbest} (smell flags={rv:.0f})")
    print(f"Best in whole codebase: row {bk} (smell flags={bv:.0f})")
    print(f"Ranks (0 is best, ties share): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
