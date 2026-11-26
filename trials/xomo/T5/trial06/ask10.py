import sys
import json
from ezr import Tbl, csv, the, srand, shuffle, ranks, rounded


def main(path, reps=20):
    srand(the.seed)
    tbl = Tbl(csv(path))
    rows = tbl.rows
    index = {id(r): i for i, r in enumerate(rows)}
    Y = tbl.Y()
    budget = 12

    # picker: active learning, looks at the goals of at most 12 rows
    picks, pscores = [], []
    for _ in range(reps):
        lab = tbl.acquirer(budget)
        b = lab[0]
        picks.append(index[id(b)])
        pscores.append(Y(b))

    # random: best of 12 random rows
    rscores = []
    for _ in range(reps):
        s = shuffle(rows)[:budget]
        rscores.append(min(Y(r) for r in s))

    # true best row in the whole set
    best = min(rows, key=Y)
    bscores = [Y(best)] * reps

    res = ranks({"picker": pscores, "random": rscores, "best": bscores})
    rk = res["ranks"]

    def med(t):
        t = sorted(t)
        return t[len(t) // 2]

    print("distance to heaven (lower is better), %d repeats, %d labels each"
          % (reps, budget))
    for k, v in (("picker", pscores), ("random", rscores), ("best", bscores)):
        print("%-7s median=%s min=%s max=%s rank=%d" % (
            k, rounded(med(v), 3), rounded(min(v), 3),
            rounded(max(v), 3), rk[k]))
    print("picker chose row %d; true best is row %d"
          % (picks[0], index[id(best)]))
    print("RESULT " + json.dumps({
        "ranks": {"picker": rk["picker"], "random": rk["random"],
                  "best": rk["best"]},
        "pick": picks[0]}))


if __name__ == "__main__":
    main(sys.argv[1])
