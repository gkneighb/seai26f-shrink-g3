import sys
import json

import numpy as np

from ask1 import to_num
from ask2 import build
from ask4 import score_all
from ask7 import select, BUDGET

TOL = 1e-9
TRIALS = 500


def analyse(path):
    header, rows, goals, feats = build(path)
    signs = [1 if header[i].endswith("+") else -1 for i in goals]
    known, G = [], []
    for n, r in enumerate(rows):
        g = [to_num(r[i]) if i < len(r) else None for i in goals]
        if all(v is not None for v in g):
            known.append(n)
            G.append(g)
    if not known:
        return None
    sc = score_all(np.array(G, float), signs)
    score = {n: float(sc[i]) for i, n in enumerate(known)}

    _, labelled, _, _ = select(path)
    cand = [n for n in labelled if n in score]
    if cand:
        pick = min(cand, key=lambda n: score[n])
    else:
        pick = known[0]

    rng = np.random.RandomState(1)
    k = min(BUDGET, len(known))
    bests = []
    for _ in range(TRIALS):
        s = rng.choice(len(known), size=k, replace=False)
        bests.append(min(score[known[j]] for j in s))
    rand_val = float(np.median(bests))
    best_row = min(known, key=lambda n: score[n])
    return score, pick, rand_val, best_row, float(np.mean(bests))


def dense_rank(vals):
    out = {}
    for name, v in vals.items():
        out[name] = sum(1 for o in vals.values() if o < v - TOL)
    # compress to dense ranks
    uniq = sorted(set(out.values()))
    return {k: uniq.index(v) for k, v in out.items()}


def main():
    path = sys.argv[1]
    res = analyse(path)
    if res is None:
        print("No plans with recorded outcomes.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    score, pick, rand_val, best_row, rand_mean = res
    vals = {"picker": score[pick], "random": rand_val, "best": score[best_row]}
    ranks = dense_rank(vals)
    print("Combined score (0 = best on effort, months, defects, risk; 1 = worst):")
    print(f"  Picker's choice (row {pick}, best of the {BUDGET} rows it examined): {vals['picker']:.3f}")
    print(f"  Random 12 (best of 12, median over {TRIALS} draws): {vals['random']:.3f}"
          f" (mean {rand_mean:.3f})")
    print(f"  Best plan in whole set (row {best_row}): {vals['best']:.3f}")
    print(f"Ranks (0 = best): picker {ranks['picker']}, random {ranks['random']}, best {ranks['best']}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
