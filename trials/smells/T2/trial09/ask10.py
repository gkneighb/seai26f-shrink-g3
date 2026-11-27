import sys
import json
import random

from ask1 import load, to_num
from ask7 import rank_methods


def row_score(header, rows, i):
    idx = {h: j for j, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    s = 0.0
    for g in goals:
        j = idx[g]
        v = to_num(rows[i][j]) if j < len(rows[i]) else None
        if v is not None and v == v:
            s += v
    return s


def dense_ranks(vals):
    # higher value is better; rank 0 is best; equal values share a rank
    distinct = sorted(set(vals.values()), reverse=True)
    return {k: distinct.index(v) for k, v in vals.items()}


def compare(header, rows, seed=1):
    n = len(rows)
    if n == 0:
        return None
    ranked = rank_methods(header, rows)
    picks = [i for _, i in ranked[:12]]
    # the picker looks at the goals of these (at most 12) rows only
    pscores = [(row_score(header, rows, i), -k, i) for k, i in enumerate(picks)]
    pbest = max(pscores)
    pick = pbest[2]
    pval = pbest[0]
    rng = random.Random(seed)
    rnd = rng.sample(range(n), min(12, n))
    rval = max(row_score(header, rows, i) for i in rnd)
    bval = max(row_score(header, rows, i) for i in range(n))
    ranks = dense_ranks({"picker": pval, "random": rval, "best": bval})
    return pick, picks, rnd, pval, rval, bval, ranks


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    res = compare(header, rows)
    if res is None:
        print("No data.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    pick, picks, rnd, pval, rval, bval, ranks = res
    print(f"Picker's 12 rows (from metrics only): {picks}")
    print(f"Best of those by goals: row {pick} with smells flagged={pval:g}")
    print(f"12 random rows: {sorted(rnd)}; best smells flagged={rval:g}")
    print(f"Worst offender in whole codebase: smells flagged={bval:g}")
    print(f"Ranks (0 is best, ties share): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
