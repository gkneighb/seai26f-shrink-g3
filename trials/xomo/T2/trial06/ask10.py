import sys
import json
import random

from ask1 import load, rank
from ask7 import choose

K = 12
TRIALS = 200
SAME = 0.05  # two ways are tied if under 5% of all plans lie between them


def evaluate(path):
    header, rows = load(path)
    goals, scored = rank(header, rows)
    score = {idx: d for d, idx, _ in scored}
    ordered = sorted(score.values())
    n = len(ordered)

    labelled, picks, allsc = choose(path)
    valid_picks = [i for i in picks if i in score]
    pick = min(valid_picks, key=lambda i: (allsc[i][0], i)) if valid_picks else None
    pick_score = score[pick] if pick is not None else max(ordered)

    rng = random.Random(1)
    ids = list(score)
    bests = []
    sample = None
    for t in range(TRIALS):
        s = rng.sample(ids, min(K, len(ids)))
        if t == 0:
            sample = s
        bests.append(min(score[i] for i in s))
    bests.sort()
    rand_score = bests[len(bests) // 2]
    best_row = scored[0][1]
    best_score = scored[0][0]

    def pct(v):
        return sum(1 for x in ordered if x < v) / float(n)

    vals = {"picker": pick_score, "random": rand_score, "best": best_score}
    order = sorted(vals, key=lambda k: vals[k])
    ranks = {}
    r = -1
    first = None
    for k in order:
        if first is None or abs(pct(vals[k]) - pct(vals[first])) >= SAME:
            r += 1
            first = k
        ranks[k] = r
    return pick, vals, ranks, best_row, labelled, picks, sample, pct, n


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    pick, vals, ranks, best_row, labelled, picks, sample, pct, n = evaluate(sys.argv[1])
    print("Comparison of three ways of choosing a plan (score = distance from ideal, 0 = best).")
    print("Picker: looked at goals of %d rows, recommended %d, best of them is row %s."
          % (len(labelled), len(picks), pick))
    print("Random: best of %d random rows (median over %d random draws)." % (K, TRIALS))
    print("Best: the single best row in the set (row %d), out of %d plans." % (best_row, n))
    print("way\tscore\tbetter-than-share-of-plans\trank")
    for k in ("picker", "random", "best"):
        print("%s\t%.4f\t%.1f%%\t%d" % (k, vals[k], 100 * (1 - pct(vals[k])), ranks[k]))
    print("Rank 0 is best; ways that cannot be told apart share a rank.")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
