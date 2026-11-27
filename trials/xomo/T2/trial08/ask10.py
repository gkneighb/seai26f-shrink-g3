import sys
import json
import random
from statistics import median

from ask1 import load, score_rows
from ask7 import choose


def dense_ranks(scores, tol=0.05):
    order = sorted(scores, key=lambda k: scores[k])
    ranks = {}
    rank = 0
    anchor = None
    for k in order:
        if anchor is None:
            anchor = scores[k]
        elif scores[k] - anchor > tol:
            rank += 1
            anchor = scores[k]
        ranks[k] = rank
    return ranks


def analyse(path, budget=12, trials=200):
    header, data = load(path)
    n = len(data)
    scored, _ = score_rows(header, data, list(range(n)))
    if not scored:
        print("No usable rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    dist = {r: d for d, r in scored}
    best_row = scored[0][1]
    res = choose(path, budget=budget)
    labelled, picks = res[2], res[3]
    cand = [r for r in labelled if r in dist]
    pick = min(cand, key=lambda r: dist[r]) if cand else best_row

    rng = random.Random(0)
    usable = list(dist)
    k = min(budget, len(usable))
    results = []
    for _ in range(trials):
        s = rng.sample(usable, k)
        results.append(min(dist[r] for r in s))
    rand_score = median(results)
    sample = random.Random(1).sample(usable, k)
    sample_best = min(sample, key=lambda r: dist[r])

    scores = {"picker": dist[pick], "random": rand_score, "best": dist[best_row]}
    ranks = dense_ranks(scores)

    print(f"Distance to ideal over all {len(dist)} rows (lower is better; 0 = ideal on all goals).")
    print(f"Picker: reviewed {len(labelled)} rows, chose row {pick}, distance {dist[pick]:.4f}")
    print(f"Random 12: typical (median of {trials} draws) best-of-12 distance {rand_score:.4f}; "
          f"one example draw {sorted(sample)} -> row {sample_best}, distance {dist[sample_best]:.4f}")
    print(f"True best: row {best_row}, distance {dist[best_row]:.4f}")
    for name in ("best", "picker", "random"):
        print(f"{name}: rank {ranks[name]}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


def main():
    analyse(sys.argv[1])


if __name__ == "__main__":
    main()
