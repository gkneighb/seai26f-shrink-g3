import sys
import json
import random

from ask1 import load, num
from ask2 import GOALS
from ask7 import pick


def row_score(header, rows, r):
    col = {h: i for i, h in enumerate(header)}
    s = 0.0
    for g in GOALS:
        i = col.get(g)
        if i is not None and i < len(rows[r]):
            v = num(rows[r][i])
            if v is not None:
                s += v
    return s


def compare(header, rows, k=12, seed=1):
    n = len(rows)
    top, _ = pick(header, rows, k)
    scores = [row_score(header, rows, r) for r in range(n)]
    picker_row = max(top, key=lambda r: (scores[r], -top.index(r)))
    rng = random.Random(seed)
    rand_rows = rng.sample(range(n), min(k, n))
    rand_row = max(rand_rows, key=lambda r: (scores[r], -r))
    best_row = max(range(n), key=lambda r: (scores[r], -r))
    vals = {"picker": scores[picker_row], "random": scores[rand_row],
            "best": scores[best_row]}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {k_: distinct.index(v) for k_, v in vals.items()}
    return ranks, picker_row, rand_row, best_row, vals, top, rand_rows


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    if not rows:
        print("No data.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0},
                                      "pick": -1}))
        return
    ranks, pr, rr, br, vals, top, rand_rows = compare(header, rows)
    print("Smell score = Is_LM+ + Is_FE+ (2 is worst, 0 is clean).")
    print(f"Picker (12 methods chosen by metrics, then checked their labels): "
          f"best is row {pr}, score {vals['picker']:g}")
    print(f"Random (12 random methods, labels checked): best is row {rr}, "
          f"score {vals['random']:g}")
    print(f"Worst offender in whole codebase: row {br}, score {vals['best']:g}")
    print("Rank 0 is best; equal scores share a rank: "
          f"picker={ranks['picker']}, random={ranks['random']}, best={ranks['best']}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pr}))


if __name__ == "__main__":
    main()
