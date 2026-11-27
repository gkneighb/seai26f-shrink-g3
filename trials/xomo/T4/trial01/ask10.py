import sys
import json
import numpy as np

from ask1 import load, rank
from ask3 import compare
from ask7 import select


def evaluate(header, data, seed=0):
    _, scored = rank(header, data)
    sc = {n: d for d, n, _ in scored}
    labelled, picks, known = select(header, data)
    picks = [p for p in picks if p in sc] or picks
    pick = min(picks, key=lambda i: sc.get(i, float("inf")))
    rng = np.random.default_rng(seed)
    pool = list(sc.keys())
    rnd = [int(x) for x in rng.choice(pool, size=min(12, len(pool)), replace=False)]
    best_row = scored[0][1]
    best = scored[0][0]
    pk = [sc[i] for i in picks if i in sc]
    rd = [sc[i] for i in rnd]
    ents = {
        "best": (best, [best]),
        "picker": (sc.get(pick, float("inf")), pk),
        "random": (float(np.median(rd)), rd),
    }
    # order by representative value
    order = sorted(ents, key=lambda k: ents[k][0] if k != "picker" else float(np.median(pk)))

    def same(a, b):
        if a == "best" or b == "best":
            o = b if a == "best" else a
            if o == "picker":
                return sc.get(pick, float("inf")) <= best + 1e-12
            return min(rd) <= best + 1e-12
        return compare(pk, rd)["verdict"] == "SAME"

    ranks = {}
    r = 0
    head = order[0]
    ranks[head] = 0
    for k in order[1:]:
        if not same(head, k):
            r += 1
            head = k
        ranks[k] = r
    return ranks, pick, picks, rnd, sc, best_row, labelled


def main():
    header, data = load(sys.argv[1])
    ranks, pick, picks, rnd, sc, best_row, labelled = evaluate(header, data)
    print("Picker looked at the goals of %d rows." % len(labelled))
    print("Picker's twelve:", picks)
    print("  scores (lower is better): " + ", ".join("%.3f" % sc[i] for i in picks if i in sc))
    print("Random twelve:", rnd)
    print("  scores: " + ", ".join("%.3f" % sc[i] for i in rnd))
    print("True best row: %d (score %.3f)" % (best_row, sc[best_row]))
    print("Picker's single choice: row %d (score %.3f)" % (pick, sc.get(pick, float("nan"))))
    print("Ranks (0 is best, ties share a rank):", ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
