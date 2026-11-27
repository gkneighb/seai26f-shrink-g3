import sys
from ezr import Tbl, csv, ranks, srand, some, the, rounded


def run(file, reps=20):
    t = Tbl(csv(file))
    rows = t.rows
    index = {id(r): i for i, r in enumerate(rows)}
    y = t.Y()
    budget = 12

    srand(the.seed)
    pick = None
    picker, rand = [], []
    for k in range(reps):
        lab = t.acquirer(budget)
        win = lab[0]
        if pick is None:
            pick = index[id(win)]
        picker.append(y(win))
        rand.append(min(y(r) for r in some(rows, budget)))
    bestrow = min(rows, key=y)
    best = [y(bestrow)] * reps

    res = ranks({"picker": picker, "random": rand, "best": best})
    rk = res["ranks"]

    print("distance to heaven (lower is better), %d repeats, %d labels each"
          % (reps, budget))
    for name, v in (("picker", picker), ("random", rand), ("best", best)):
        s = sorted(v)
        print("  %-7s median %s  rank %d"
              % (name, rounded(s[len(s) // 2], 3), rk[name]))
    print("picker chose row", pick, "; true best row", index[id(bestrow)])
    return rk, pick


def main():
    import json
    rk, pick = run(sys.argv[1])
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"],
                                            "random": rk["random"],
                                            "best": rk["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    main()
