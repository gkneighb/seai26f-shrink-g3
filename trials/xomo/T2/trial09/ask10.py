import sys
import json
import random

from ask1 import load, score_rows
from ask7 import choose


def pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def main():
    header, rows = load(sys.argv[1])
    scored, gi, data = score_rows(header, rows)
    if not scored:
        print("No scorable rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    sc = {n: d for d, n in scored}
    best_row = scored[0][1]
    best = scored[0][0]

    res = choose(header, rows)
    labelled, picks = res[0], res[1]
    pick = picks[0] if picks else (labelled[0] if labelled else best_row)
    psc = sc.get(pick, 1.0)

    rnd = random.Random(1)
    ids = list(sc)
    trials = []
    for _ in range(200):
        s = rnd.sample(ids, min(12, len(ids)))
        trials.append(min(sc[n] for n in s))
    rmed = pct(trials, 0.5)
    lo, hi = pct(trials, 0.1), pct(trials, 0.9)

    tol = 0.01
    items = {"picker": psc, "random": rmed, "best": best}

    def same(a, b):
        if {a, b} == {"picker", "random"}:
            return lo - 1e-12 <= psc <= hi + 1e-12
        return abs(items[a] - items[b]) <= tol

    order = sorted(items, key=lambda k: items[k])
    ranks = {}
    r = 0
    lead = order[0]
    ranks[lead] = 0
    for k in order[1:]:
        if not same(k, lead):
            r += 1
            lead = k
        ranks[k] = r

    print("Scores = normalised distance to ideal over all goals (0 is best).")
    print("Picker (looked at %d rows' goals): row %d, score %.3f" % (len(labelled), pick, psc))
    print("Random 12 (best of 12, 200 repeats): median %.3f, 10th-90th pct %.3f..%.3f" % (rmed, lo, hi))
    print("Best in whole set: row %d, score %.3f" % (best_row, best))
    print("Ranks (0 best, ties shared): " + ", ".join("%s=%d" % (k, ranks[k]) for k in ("picker", "random", "best")))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
