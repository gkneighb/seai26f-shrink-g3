import sys
import json
import random

from ask1 import load, score_rows


def evaluate(path, trials=200, seed=1):
    from ask7 import choose
    header, data = load(path)
    n = len(data)
    if n == 0:
        return None
    allrows = list(range(n))
    _, scores = score_rows(header, data, allrows)
    labelled, _ = choose(path)
    pick = min(labelled, key=lambda r: (scores[r], r))
    best_row = min(allrows, key=lambda r: (scores[r], r))
    rng = random.Random(seed)
    k = min(12, n)
    rand = sorted(min(scores[r] for r in rng.sample(allrows, k)) for _ in range(trials))
    ps, bs = scores[pick], scores[best_row]
    eps = 0.02
    lo = rand[int(0.05 * (trials - 1))]
    hi = rand[int(0.95 * (trials - 1))]
    rmed = rand[trials // 2]
    same_pr = lo - eps <= ps <= hi + eps
    same_pb = ps - bs <= eps
    frac = sum(1 for x in rand if x <= bs + eps) / trials
    same_rb = frac >= 0.05
    vals = {"picker": ps, "random": rmed, "best": bs}
    same = {("picker", "random"): same_pr, ("picker", "best"): same_pb,
            ("random", "best"): same_rb}

    def isame(a, b):
        return same.get((a, b), same.get((b, a)))

    ranks = {}
    for a in vals:
        ranks[a] = sum(1 for b in vals
                       if b != a and not isame(a, b) and vals[b] < vals[a])
    return pick, best_row, ps, bs, rmed, lo, hi, ranks, k


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    res = evaluate(sys.argv[1])
    if res is None:
        print("No data.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    pick, best_row, ps, bs, rmed, lo, hi, ranks, k = res
    print("Distance from ideal on all four goals (lower is better):")
    print(f"  picker (examined at most 12 rows) chose row {pick}: {ps:.3f}")
    print(f"  random {k} rows, best of them: median {rmed:.3f} "
          f"(90% of 200 draws between {lo:.3f} and {hi:.3f})")
    print(f"  best plan in whole set, row {best_row}: {bs:.3f}")
    print("Ranks (0 best, ties shared): " + ", ".join(f"{a}={b}" for a, b in ranks.items()))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
