import sys
import json
import random

from ask1 import load, num
from ask2 import GOALS
from ask7 import heuristic, N


def row_score(header, rows, k):
    col = {h: i for i, h in enumerate(header)}
    s = 0.0
    for g in GOALS:
        i = col.get(g)
        if i is None or i >= len(rows[k]):
            continue
        v = num(rows[k][i])
        if v:
            s += v
    return s


def analyse(path):
    header, rows = load(path)
    n = len(rows)
    if n == 0:
        return None
    h = heuristic(header, rows)
    order = sorted(range(n), key=lambda i: (-h[i], i))
    picks = order[:N]
    # picker looks at goals of at most 12 rows and chooses the best of them
    pick = max(picks, key=lambda i: (row_score(header, rows, i), -picks.index(i)))
    pick_score = row_score(header, rows, pick)

    rng = random.Random(12345)
    rand_rows = rng.sample(range(n), min(N, n))
    rand_best = max(rand_rows, key=lambda i: (row_score(header, rows, i), -i))
    rand_score = row_score(header, rows, rand_best)

    scores = [row_score(header, rows, i) for i in range(n)]
    best_row = max(range(n), key=lambda i: (scores[i], -i))
    best_score = scores[best_row]

    # expected random baseline over many draws, for context
    trials = 500
    tot = 0.0
    for _ in range(trials):
        s = rng.sample(range(n), min(N, n))
        tot += max(scores[i] for i in s)
    exp_rand = tot / trials

    vals = {"picker": pick_score, "random": rand_score, "best": best_score}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {k: distinct.index(v) for k, v in vals.items()}
    return {
        "picks": picks, "pick": pick, "rand_rows": rand_rows,
        "vals": vals, "best_row": best_row, "ranks": ranks,
        "exp_rand": exp_rand, "n": n,
    }


def main():
    res = analyse(sys.argv[1])
    if res is None:
        print("No data rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return
    v = res["vals"]
    print("Comparison of three ways to find a smelly method (score = Is_LM+ + Is_FE+, max 2):")
    print(f"  My picker (12 heuristic picks, goals of those 12 inspected): "
          f"row {res['pick']} with score {v['picker']:.0f}")
    print(f"  12 random rows {sorted(res['rand_rows'])}: best score {v['random']:.0f} "
          f"(average over 500 random draws: {res['exp_rand']:.2f})")
    print(f"  Worst offender in the whole codebase: row {res['best_row']} with score {v['best']:.0f}")
    print("Rank 0 is best; ways with equal scores share a rank.")
    print("RESULT " + json.dumps({"ranks": res["ranks"], "pick": res["pick"]}))


if __name__ == "__main__":
    main()
