import sys
import json
import random

from ask1 import load, score_rows
from ask7 import choose


def evaluate(header, data, reps=500, seed=1, eps=0.01):
    n = len(data)
    allscored = score_rows(header, data, list(range(n)))
    if not allscored:
        return None
    dist = {m: d for d, m in allscored}
    best_row = allscored[0][1]
    d_best = allscored[0][0]

    res = choose(header, data)
    labelled = res[0]
    lab = [m for m in labelled if m in dist]
    pick = min(lab, key=lambda m: dist[m]) if lab else best_row
    d_pick = dist[pick]

    rng = random.Random(seed)
    pool = list(dist)
    k = min(12, len(pool))
    rbest = []
    for _ in range(reps):
        s = rng.sample(pool, k)
        rbest.append(min(dist[m] for m in s))
    rbest.sort()
    d_rand = rbest[len(rbest) // 2]

    def frac_as_good(x):
        return sum(1 for v in rbest if v <= x + eps) / len(rbest)

    def tie_random(x):
        f = frac_as_good(x)
        return 0.05 <= f <= 0.95 or abs(d_rand - x) <= eps

    items = [("best", d_best), ("picker", d_pick), ("random", d_rand)]
    items.sort(key=lambda t: t[1])

    def tie(a, b):
        names = {a, b}
        if names == {"best", "picker"}:
            return abs(d_pick - d_best) <= eps
        if names == {"picker", "random"}:
            return tie_random(d_pick)
        return tie_random(d_best)

    ranks = {}
    r = 0
    leader = None
    for name, _ in items:
        if leader is None:
            ranks[name] = 0
            leader = name
        elif tie(leader, name):
            ranks[name] = r
        else:
            r += 1
            ranks[name] = r
            leader = name
    return ranks, pick, d_pick, d_rand, d_best, best_row, labelled, rbest


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    out = evaluate(header, data)
    if out is None:
        print("No complete plans to evaluate.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    ranks, pick, dp, dr, db, brow, labelled, rbest = out
    print("Comparing by distance from the ideal (lower is better, goals normalised over the "
          "whole set), taking the best row each method finds.")
    print(f"Picker (looked at goals of {len(labelled)} rows): best row {pick}, distance={dp:.4f}")
    print(f"Random 12 (500 repeated draws): median best distance={dr:.4f}, "
          f"range {rbest[0]:.4f}..{rbest[-1]:.4f}")
    print(f"True best in whole set: row {brow}, distance={db:.4f}")
    print("Ranks (0 best, ties share a rank): "
          f"picker={ranks['picker']}, random={ranks['random']}, best={ranks['best']}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
