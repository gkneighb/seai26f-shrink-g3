import json
import sys

import numpy as np

from ask1 import load, score_rows
from ask7 import choose, scores_of


def rank_all(vals, eps):
    order = sorted(vals, key=lambda k: vals[k])
    ranks = {}
    r = 0
    start = None
    for k in order:
        if start is None:
            start = vals[k]
        elif vals[k] - start > eps:
            r += 1
            start = vals[k]
        ranks[k] = r
    return ranks


def main():
    path = sys.argv[1]
    header, data = load(path)
    gi, vals, scores = score_rows(header, data)
    _, _, labels = choose(path)
    local = scores_of(labels)
    cands = [n for n in local if n in scores]
    pick = min(cands, key=lambda n: (scores[n], n)) if cands else min(scores, key=scores.get)
    p_score = scores[pick]

    rng = np.random.default_rng(1)
    pool = sorted(scores)
    k = min(12, len(pool))
    trials = []
    for _ in range(500):
        s = rng.choice(pool, size=k, replace=False)
        trials.append(min(scores[int(n)] for n in s))
    trials = np.array(trials)
    r_score = float(np.median(trials))
    best_row = min(scores, key=lambda n: (scores[n], n))
    b_score = scores[best_row]

    eps = max(0.5 * float(trials.std()), 1e-9)
    ranks = rank_all({"picker": p_score, "random": r_score, "best": b_score}, eps)

    print("Scores are normalised distances to the ideal point over EFFORT-, MONTHS-, DEFECTS-, RISKS- (lower is better).")
    print(f"Picker (examined {len(labels)} rows): chose row {pick}, score={p_score:.4f}")
    print(f"Random 12 rows (best of 12, median over 500 draws): score={r_score:.4f} "
          f"(10th-90th percentile {np.quantile(trials, 0.1):.4f}-{np.quantile(trials, 0.9):.4f})")
    print(f"Best plan in whole set: row {best_row}, score={b_score:.4f}")
    print(f"Methods closer than {eps:.4f} are treated as indistinguishable.")
    print(f"Ranks (0 = best): picker={ranks['picker']}, random={ranks['random']}, best={ranks['best']}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
