import sys
import json

from ask1 import load, build
from ask7 import heuristic


def values(path):
    import numpy as np
    header, rows = load(path)
    X, goals, feats = build(header, rows)
    n = len(rows)
    v = np.zeros(n)
    for g in goals:
        v += np.nan_to_num(X[:, g], nan=0.0)
    return n, v


def compare(path, k=12, seed=0):
    import numpy as np
    n, v = values(path)
    if n == 0:
        return None
    _, score = heuristic(path)  # uses no goal labels
    order = sorted(range(n), key=lambda i: (-score[i], i))
    picks = order[:k]
    # picker looks at the goals of at most k rows and chooses the best of them
    pick = max(picks, key=lambda i: (v[i], -picks.index(i)))
    rng = np.random.default_rng(seed)
    rnd = [int(i) for i in rng.choice(n, size=min(k, n), replace=False)]
    rnd_best = max(rnd, key=lambda i: (v[i], -i))
    true_best = int(max(range(n), key=lambda i: (v[i], -i)))
    vals = {"picker": float(v[pick]), "random": float(v[rnd_best]), "best": float(v[true_best])}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {name: distinct.index(x) for name, x in vals.items()}
    return pick, picks, rnd, rnd_best, true_best, vals, ranks, v


def main():
    path = sys.argv[1]
    res = compare(path)
    if res is None:
        print("No rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return
    pick, picks, rnd, rnd_best, true_best, vals, ranks, v = res
    print(f"Picker: reviewed 12 heuristic picks {picks}; chose row {pick} "
          f"(goal sum {vals['picker']:g}); {int((v[picks] > 0).sum())} of 12 are smelly.")
    print(f"Random: 12 random rows {rnd}; best is row {rnd_best} "
          f"(goal sum {vals['random']:g}); {int((v[rnd] > 0).sum())} of 12 are smelly.")
    print(f"Best in codebase: row {true_best} (goal sum {vals['best']:g}).")
    print("Ranks (0 = best, ties share a rank): " + json.dumps(ranks))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
