import sys
import json
import random

from ask1 import load, score_rows
from ask7 import select, BUDGET


def dense_ranks(vals, eps=1e-9):
    order = sorted(vals, key=lambda k: vals[k])
    ranks = {}
    r = -1
    prev = None
    for k in order:
        if prev is None or vals[k] - prev > eps:
            r += 1
            prev = vals[k]
        ranks[k] = r
    return ranks


def compare(header, rows, seed=1):
    true = {n: s for s, n in score_rows(header, rows)}
    inf = float("inf")
    labelled, picks, combined, scores = select(header, rows)
    rng = random.Random(seed)
    rand = rng.sample(range(len(rows)), min(BUDGET, len(rows)))
    best_row = min(true, key=lambda n: (true[n], n)) if true else None
    pick = picks[0] if picks else None
    val = {
        "picker": min((true.get(n, inf) for n in picks), default=inf),
        "random": min((true.get(n, inf) for n in rand), default=inf),
        "best": true[best_row] if best_row is not None else inf,
    }
    return val, dense_ranks(val), pick, picks, rand, best_row, len(labelled)


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    val, ranks, pick, picks, rand, best_row, nlab = compare(header, rows)
    print("Distance to the ideal (0 = best) of the best plan in each set, "
          "computed from the true goals of every plan:")
    print(f"Picker (looked at goals of {nlab} plans), twelve {picks}: "
          f"best distance {val['picker']:.4f}, rank {ranks['picker']}")
    print(f"Random twelve {rand}: best distance {val['random']:.4f}, "
          f"rank {ranks['random']}")
    print(f"Best plan in the whole set (row {best_row}): distance "
          f"{val['best']:.4f}, rank {ranks['best']}")
    print(f"Picker's top choice: row {pick}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
