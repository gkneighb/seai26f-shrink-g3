import sys
import json
import random

from ask1 import load
from ask2 import build, to_num
from ask7 import pick


def row_value(get, row, goals):
    s = 0.0
    for g in goals:
        v = to_num(get(row, g))
        if v is not None and v > 0:
            s += 1.0
    return s


def compare(path, k=12, seed=0):
    picks, score, rows, get = pick(path, k)
    header, _ = load(path)[0], None
    goals = [h for h in header if h.endswith("+")]
    n = len(rows)
    vals = [row_value(get, r, goals) for r in rows]
    # picker: inspect goals of the (at most 12) picked rows, choose the best
    chosen = max(picks, key=lambda i: (vals[i], -picks.index(i))) if picks else -1
    rng = random.Random(seed)
    rnd = rng.sample(range(n), min(k, n))
    rbest = max(rnd, key=lambda i: (vals[i], -i)) if rnd else -1
    gbest = max(range(n), key=lambda i: (vals[i], -i)) if n else -1
    return picks, chosen, rnd, rbest, gbest, vals


def main():
    picks, chosen, rnd, rbest, gbest, vals = compare(sys.argv[1])
    v = {
        "picker": vals[chosen] if chosen >= 0 else 0.0,
        "random": vals[rbest] if rbest >= 0 else 0.0,
        "best": vals[gbest] if gbest >= 0 else 0.0,
    }
    distinct = sorted(set(v.values()), reverse=True)
    ranks = {k: distinct.index(x) for k, x in v.items()}
    print(f"Picker's twelve: {picks}")
    print(f"  best of them (labels inspected for these 12 rows only): row {chosen}, smell labels={v['picker']:.0f}")
    print(f"Random twelve: {rnd}")
    print(f"  best of them: row {rbest}, smell labels={v['random']:.0f}")
    print(f"Worst offender in whole codebase: row {gbest}, smell labels={v['best']:.0f}")
    print("Rank 0 is best; equal scores share a rank.")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(chosen)}))


if __name__ == "__main__":
    main()
