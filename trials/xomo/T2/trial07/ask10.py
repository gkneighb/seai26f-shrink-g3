import sys
import json
import random
from ask1 import load, score_rows
from ask7 import choose

EPS = 0.02
TRIALS = 200


def evaluate(header, rows):
    gi, vals, scores = score_rows(header, rows)
    order, picks = choose(header, rows)
    seen = [n for n in order if n in scores]
    if seen:
        pick = min(seen, key=lambda n: (scores[n], n))
    else:
        pick = min(scores, key=lambda n: (scores[n], n))
    ids = sorted(scores)
    rng = random.Random(1)
    bests = []
    sample = None
    for t in range(TRIALS):
        s = rng.sample(ids, min(12, len(ids)))
        if sample is None:
            sample = s
        bests.append(min(scores[n] for n in s))
    bests.sort()
    rand = bests[len(bests) // 2]
    best_row = min(ids, key=lambda n: (scores[n], n))
    vals3 = {"picker": scores[pick], "random": rand, "best": scores[best_row]}
    names = sorted(vals3, key=lambda k: vals3[k])
    ranks = {}
    r = 0
    start = None
    for k in names:
        if start is None:
            start = vals3[k]
        elif vals3[k] - start > EPS:
            r += 1
            start = vals3[k]
        ranks[k] = r
    return pick, best_row, order, vals3, ranks, sample, len(ids)


def main():
    header, rows = load(sys.argv[1])
    pick, best_row, order, v, ranks, sample, n = evaluate(header, rows)
    print("Comparison on distance from ideal (0 = ideal, lower is better), %d scored rows" % n)
    print("Picker: looked at goals of %d rows (%s); chosen row %d, score %.4f, rank %d"
          % (len(order), ", ".join(map(str, order)), pick, v["picker"], ranks["picker"]))
    print("Random: best of 12 random rows, typical (median of %d repeats) score %.4f, rank %d"
          % (TRIALS, v["random"], ranks["random"]))
    print("Best in whole set: row %d, score %.4f, rank %d" % (best_row, v["best"], ranks["best"]))
    print("Scores within %.2f are treated as indistinguishable and share a rank." % EPS)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
