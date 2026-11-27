import sys, json, random
from ezr import Tbl, csv
from ask7 import choose


def load(path):
    return Tbl(csv(path))


def sd(xs):
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)) ** 0.5


def assign(vals, eps):
    order = sorted(vals, key=lambda k: vals[k])
    ranks, rank, head = {}, -1, None
    for k in order:
        if head is None or vals[k] - vals[head] > eps:
            rank += 1
            head = k
        ranks[k] = rank
    return ranks


def analyse(t):
    cand = [i for i, r in enumerate(t.rows)
            if all(r[y.at] != "?" for y in t.cols.y)]
    d = {i: t.disty(t.rows[i]) for i in cand}
    labelled, picks, score = choose(t, cand)
    pick = min(labelled, key=lambda i: (score[i], i))
    rng = random.Random(1)
    trials = []
    for _ in range(100):
        s = rng.sample(cand, min(12, len(cand)))
        trials.append(min(d[i] for i in s))
    trials.sort()
    rand_med = trials[len(trials) // 2]
    best_row = min(cand, key=lambda i: (d[i], i))
    vals = {"picker": d[pick], "random": rand_med, "best": d[best_row]}
    eps = 0.35 * sd(list(d.values()))
    return assign(vals, eps), pick, vals, best_row, labelled, picks, d


def main(argv):
    t = load(argv[1])
    ranks, pick, vals, best_row, labelled, picks, d = analyse(t)
    print("Distance to heaven (0 = ideal), lower is better:")
    print("  picker (best of %d rows looked at): row %d, d2h=%.4f"
          % (len(labelled), pick, vals["picker"]))
    print("  random (best of 12 random rows, median over 100 draws): d2h=%.4f"
          % vals["random"])
    print("  true best in the whole set: row %d, d2h=%.4f"
          % (best_row, vals["best"]))
    print("Ranks (0 best, ties share): %s" % ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main(sys.argv)
