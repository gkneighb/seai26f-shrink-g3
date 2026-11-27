import sys
import json
import random

from ask1 import load
from ask4 import goal_sum
from ask7 import pick


def value(row, gi):
    v = goal_sum(row, gi)
    return 0.0 if v is None else v


def compare(header, rows, k=12, seed=0):
    gi = [i for i, h in enumerate(header) if h.endswith("+")]
    vals = [value(r, gi) for r in rows]
    top, _ = pick(header, rows, k)
    # the picker looks at goals of only these (at most 12) rows
    chosen = max(top, key=lambda i: (vals[i], -top.index(i)))
    rng = random.Random(seed)
    rand_rows = rng.sample(range(len(rows)), min(k, len(rows)))
    rand_best = max(rand_rows, key=lambda i: vals[i])
    best = max(range(len(rows)), key=lambda i: vals[i])
    v = {"picker": vals[chosen], "random": vals[rand_best], "best": vals[best]}
    distinct = sorted(set(v.values()), reverse=True)
    ranks = {name: distinct.index(x) for name, x in v.items()}
    return chosen, top, rand_rows, rand_best, best, v, ranks, vals


def main():
    header, rows = load(sys.argv[1])
    chosen, top, rand_rows, rand_best, best, v, ranks, vals = compare(header, rows)
    print(f"Picker's twelve: {top}")
    print(f"  best of them: row {chosen}, smells found = {v['picker']:g}")
    print(f"Random twelve: {rand_rows}")
    print(f"  best of them: row {rand_best}, smells found = {v['random']:g}")
    print(f"Worst offender in whole codebase: row {best}, smells found = {v['best']:g}")
    n = len(vals)
    if n:
        print(f"Average smells per method overall: {sum(vals) / n:.3f}; "
              f"in picker's twelve: {sum(vals[i] for i in top) / max(1, len(top)):.3f}; "
              f"in random twelve: {sum(vals[i] for i in rand_rows) / max(1, len(rand_rows)):.3f}")
    print("Ranks (0 = best, ties share a rank): " + json.dumps(ranks))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": chosen}))


if __name__ == "__main__":
    main()
