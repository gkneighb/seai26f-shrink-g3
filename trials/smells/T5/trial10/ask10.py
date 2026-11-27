import sys, json
import ezr
from ezr import Tbl, csv, srand, some, ranks, the


def run(path):
    t = Tbl(csv(path))
    idx = {id(r): i for i, r in enumerate(t.rows)}
    n = 20
    budget = 12
    d2h = t.Y()

    pick_scores, rand_scores = [], []
    pick_row = None
    for s in range(n):
        srand(1000 + s)
        lab = t.acquirer(budget)
        best = lab[0]
        if s == 0:
            pick_row = idx[id(best)]
        pick_scores.append(d2h(best))
        srand(5000 + s)
        rs = some(t.rows, budget)
        rand_scores.append(min(d2h(r) for r in rs))

    truth = min(t.rows, key=d2h)
    best_score = d2h(truth)
    best_scores = [best_score] * n

    res = ranks({"picker": pick_scores, "random": rand_scores,
                 "best": best_scores})
    rk = res["ranks"]

    def mean(x): return sum(x) / len(x)
    print("rows:", len(t.rows), " goals:", [c.name for c in t.cols.y])
    print("distance to heaven (0 = best), mean over %d trials:" % n)
    print("  picker (<=12 labels): %.4f" % mean(pick_scores))
    print("  12 random rows:       %.4f" % mean(rand_scores))
    print("  true best row (%d):   %.4f" % (idx[id(truth)], best_score))
    print("picker chose row", pick_row, "goals",
          [t.rows[pick_row][c.at] for c in t.cols.y])
    print("ranks (0 best):", rk)
    out = {"ranks": {"picker": rk["picker"], "random": rk["random"],
                     "best": rk["best"]}, "pick": pick_row}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    run(sys.argv[1])
