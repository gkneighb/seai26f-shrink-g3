import sys
import json
import random

from ask1 import load, to_num
from ask2 import prep
from ask7 import rank_rows


def goal_sum(r, goals):
    s = 0.0
    for g in goals:
        v = to_num(r[g]) if g < len(r) else None
        if v is not None:
            s += v
    return s


def compare(header, rows, k=12, seed=2024):
    goals, _ = prep(header, rows)
    n = len(rows)
    if n == 0:
        return None
    order, _ = rank_rows(header, rows)
    picks = order[:k]
    # picker looks at the goals of only these (at most 12) rows
    pick = max(picks, key=lambda i: (goal_sum(rows[i], goals), -picks.index(i)))
    pv = goal_sum(rows[pick], goals)
    rng = random.Random(seed)
    rnd = rng.sample(range(n), min(k, n))
    rbest = max(rnd, key=lambda i: goal_sum(rows[i], goals))
    rv = goal_sum(rows[rbest], goals)
    bbest = max(range(n), key=lambda i: goal_sum(rows[i], goals))
    bv = goal_sum(rows[bbest], goals)
    vals = {"picker": pv, "random": rv, "best": bv}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {name: distinct.index(v) for name, v in vals.items()}
    return pick, pv, rbest, rv, bbest, bv, ranks, picks, rnd


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    res = compare(header, rows)
    if res is None:
        print("No data.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    pick, pv, rbest, rv, bbest, bv, ranks, picks, rnd = res
    print("Picker's twelve (code metrics only): %s" % picks)
    print("Random twelve: %s" % rnd)
    print("Picker's chosen row %d: smell flags=%g" % (pick, pv))
    print("Best of random twelve (row %d): smell flags=%g" % (rbest, rv))
    print("Worst offender in whole codebase (row %d): smell flags=%g" % (bbest, bv))
    print("Ranks (0 is best, ties share a rank): picker=%d, random=%d, best=%d"
          % (ranks["picker"], ranks["random"], ranks["best"]))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
