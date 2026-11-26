import sys
import json

import numpy as np

from ask1 import load, find_goal, parse
from ask7 import select, BUDGET


def analyse(path):
    header, gi, rows, labelled, known, score, picks = select(path)
    allv = dict(parse(rows, gi))
    ids = np.array(list(allv.keys()))
    ys = np.array([allv[i] for i in ids])
    name = header[gi]

    cand = [i for i in picks if i in allv] or [i for i in labelled if i in allv]
    pick = min(cand, key=lambda i: allv[i])
    pv = allv[pick]
    best_row = int(ids[int(np.argmin(ys))])
    bv = float(ys.min())

    rng = np.random.default_rng(0)
    k = min(BUDGET, len(ids))
    draws = np.array([ys[rng.choice(len(ids), k, replace=False)].min() for _ in range(500)])
    rv = float(np.median(draws))
    tol_r = 0.5 * float(np.percentile(draws, 75) - np.percentile(draws, 25))

    vals = {"picker": pv, "random": rv, "best": bv}

    def tie(a, b):
        if "random" in (a, b):
            return abs(vals[a] - vals[b]) <= max(tol_r, 1e-12)
        return abs(vals[a] - vals[b]) <= 1e-12

    ranks = {}
    for a in vals:
        better = {b for b in vals if b != a and vals[b] < vals[a] and not tie(a, b)}
        ranks[a] = len(better)
    # ties share the smallest rank among tied members
    for a in vals:
        for b in vals:
            if a != b and tie(a, b):
                r = min(ranks[a], ranks[b])
                ranks[a] = ranks[b] = r

    print(f"Comparison on {name} (lower is better), best bill among 12 runs each:")
    print(f"  Picker (looked at {len(labelled)} rows): chose row {pick}, bill {pv:.4f}")
    print(f"  Random 12 rows: typical best bill {rv:.4f} "
          f"(middle half of draws {np.percentile(draws, 25):.4f} to {np.percentile(draws, 75):.4f})")
    print(f"  Cheapest config ever seen: row {best_row}, bill {bv:.4f}")
    print(f"Ranks (0 is best): {ranks}")
    return {"ranks": ranks, "pick": int(pick)}


def main():
    out = analyse(sys.argv[1])
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
