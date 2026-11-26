import sys
import json

import numpy as np

from ask1 import load, to_num
from ask7 import rank_rows

GOALS = ("Is_LM+", "Is_FE+")


def goal_scores(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    gs = [g for g in GOALS if g in idx]
    out = []
    for r in rows:
        s = 0.0
        for g in gs:
            v = to_num(r[idx[g]]) if idx[g] < len(r) else None
            s += v or 0.0
        out.append(s)
    return out


def compare(header, rows, k=12, seed=0):
    n = len(rows)
    sc = goal_scores(header, rows)
    risk, _ = rank_rows(header, rows)
    order = sorted(range(n), key=lambda i: -risk[i])
    picks = order[:k]
    # the picker looks at the goals of at most k rows
    pick = max(picks, key=lambda i: (sc[i], risk[i])) if picks else None
    rng = np.random.default_rng(seed)
    rand = [int(i) for i in rng.choice(n, size=min(k, n), replace=False)] if n else []
    rand_best = max(rand, key=lambda i: sc[i]) if rand else None
    best = max(range(n), key=lambda i: sc[i]) if n else None
    vals = {"picker": sc[pick] if pick is not None else 0.0,
            "random": sc[rand_best] if rand_best is not None else 0.0,
            "best": sc[best] if best is not None else 0.0}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {k_: distinct.index(v) for k_, v in vals.items()}
    return pick, picks, rand, rand_best, best, vals, ranks


def main():
    path = sys.argv[1]
    header, rows = load(path)
    if not rows:
        print("No data.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    pick, picks, rand, rand_best, best, vals, ranks = compare(header, rows)
    print("Candidates from the metric-based picker: " + ", ".join(map(str, picks)))
    print("Random 12 rows: " + ", ".join(map(str, rand)))
    print("Goal total (Is_LM+ + Is_FE+, max 2):")
    print("  picker's choice row %d: %g" % (pick, vals["picker"]))
    print("  best of 12 random, row %d: %g" % (rand_best, vals["random"]))
    print("  best in whole codebase, row %d: %g" % (best, vals["best"]))
    print("Rank (0 = best, ties share a rank): %s" % json.dumps(ranks))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
