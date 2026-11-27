import sys
import json
import random

from ask1 import load, num
from ask7 import rank


def goal_sum(row, goals):
    s = 0.0
    for g in goals:
        v = num(row[g]) if g < len(row) else None
        if v is not None:
            s += v
    return s


def dense_ranks(vals):
    distinct = sorted(set(vals.values()), reverse=True)
    return {k: distinct.index(v) for k, v in vals.items()}


def main():
    header, rows = load(sys.argv[1])
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    total = [goal_sum(r, goals) for r in rows]

    picks = [n for _, n in rank(header, rows)[:12]]
    pick = max(picks, key=lambda n: (total[n], -picks.index(n)))
    picker_val = total[pick]

    rng = random.Random(1)
    sample = rng.sample(range(len(rows)), min(12, len(rows)))
    random_val = max(total[n] for n in sample)

    best_row = max(range(len(rows)), key=lambda n: (total[n], -n))
    best_val = total[best_row]

    ranks = dense_ranks({"picker": picker_val, "random": random_val, "best": best_val})

    print("Comparison (value = Is_LM+ plus Is_FE+ of the best row each method found):")
    print(f"  picker: reviewed 12 rows chosen by metrics, picked row {pick}, value {picker_val:g}")
    print(f"  random: best of 12 random rows {sorted(sample)}, value {random_val:g}")
    print(f"  best:   row {best_row} in the whole codebase, value {best_val:g}")
    print(f"Ranks (0 is best, ties share a rank): {ranks}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
