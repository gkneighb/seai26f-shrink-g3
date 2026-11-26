import sys, json
import random
import numpy as np
from ask1 import load
from ask2 import tofloat
from ask4 import scores_of
from ask7 import choose

EPS = 0.05  # scores within 5% of the normalised range are treated as indistinguishable
TRIALS = 200


def evaluate(path):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    idx, Y = [], []
    for k, r in enumerate(rows):
        y = [tofloat(r[i]) if i < len(r) else None for i in goals]
        if all(v is not None for v in y):
            idx.append(k)
            Y.append(y)
    S = scores_of(Y)
    score = dict(zip(idx, [float(s) for s in S]))
    best_row = min(score, key=lambda k: (score[k], k))

    _, _, labelled, order, _, _ = choose(path)
    pick = int(order[0]) if order else -1
    pick_val = score[pick] if pick in score else 1.0
    picker_scores = [score[k] for k in labelled if k in score]

    rng = random.Random(1)
    n = len(rows)
    bests = []
    sample = None
    for t in range(TRIALS):
        ch = rng.sample(range(n), min(12, n))
        vals = [score[k] for k in ch if k in score]
        bests.append(min(vals) if vals else 1.0)
        if t == 0:
            sample = ch
    rand_val = float(np.median(bests))
    return (header, rows, score, best_row, pick, pick_val, picker_scores,
            sample, rand_val, bests)


def rank(values):
    items = sorted(values.items(), key=lambda kv: kv[1])
    ranks = {}
    r = -1
    start = None
    for name, v in items:
        if start is None or v - start > EPS:
            r += 1
            start = v
        ranks[name] = r
    return ranks


def main():
    path = sys.argv[1]
    (header, rows, score, best_row, pick, pick_val, picker_scores,
     sample, rand_val, bests) = evaluate(path)
    best_val = score[best_row]
    print("Score = combined normalised distance to ideal over effort, months, defects, risk (lower is better).")
    print("Picker: looked at the goals of at most 12 rows; best found is row %d, score %.4f "
          "(its 12 looked-at rows average %.4f)." % (pick, pick_val, float(np.mean(picker_scores))))
    print("Random: best of 12 random rows, median over %d draws %.4f (range %.4f to %.4f); "
          "average score of a random row %.4f." % (
              len(bests), rand_val, min(bests), max(bests),
              float(np.mean(list(score.values())))))
    print("Best in the whole set: row %d, score %.4f." % (best_row, best_val))
    ranks = rank({"picker": pick_val, "random": rand_val, "best": best_val})
    print("Ranks (0 is best; scores within %.2f count as the same): %s" % (EPS, ranks))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
