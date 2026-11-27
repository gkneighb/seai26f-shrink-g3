import json
import sys

import numpy as np

from ask7 import heuristic


def value(G, r):
    return float(np.nansum(G[r]))


def compare(path, k=12, seed=0):
    G, score, lm, fe = heuristic(path)
    n = len(score)
    if n == 0:
        return None
    k = min(k, n)
    order = [int(i) for i in np.argsort(-score, kind="stable")]
    top = order[:k]
    # picker: inspect goals of the k top-ranked rows, choose the best one
    pick = max(top, key=lambda r: (value(G, r), score[r]))
    rng = np.random.default_rng(seed)
    rand = [int(i) for i in rng.choice(n, size=k, replace=False)]
    rbest = max(rand, key=lambda r: value(G, r))
    best = max(range(n), key=lambda r: (value(G, r), score[r]))
    vals = {"picker": value(G, pick), "random": value(G, rbest),
            "best": value(G, best)}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {name: distinct.index(v) for name, v in vals.items()}
    print(f"Picker: looked at the labels of {k} top-ranked methods and chose row {pick} "
          f"(smell score {vals['picker']:.0f}).")
    print(f"Random: best of {k} random rows is row {rbest} (smell score {vals['random']:.0f}).")
    print(f"Best in whole codebase: row {best} (smell score {vals['best']:.0f}).")
    print(f"Ranks (0 is best, ties share a rank): {ranks}")
    return ranks, pick


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    out = compare(sys.argv[1])
    if out is None:
        print("No data.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0},
                                      "pick": -1}))
        return
    ranks, pick = out
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
