import sys, json
import ezr


def load(path):
    return ezr.Tbl(ezr.csv(path))


def main(path):
    t = load(path)
    idx = {id(r): i for i, r in enumerate(t.rows)}
    Y = t.Y()
    trials = 20
    budget = ezr.the.budget
    picker, rand, pick = [], [], None
    for k in range(trials):
        ezr.srand(ezr.the.seed + k)
        lab = t.acquirer(budget)
        b = lab[0]
        if k == 0:
            pick = idx[id(b)]
        picker.append(Y(b))
        r = ezr.some(t.rows, budget)
        rand.append(min(Y(x) for x in r))
    bestrow = min(t.rows, key=Y)
    best = [Y(bestrow)] * trials
    res = ezr.ranks({"picker": picker, "random": rand, "best": best})
    rk = res["ranks"]
    print("rows:", len(t.rows), "labels used per pick:", budget)
    print("distance to heaven (lower is better), median over %d trials" % trials)
    for name, v in (("picker", picker), ("random", rand), ("best", best)):
        print("  %-7s %.3f rank %d" % (name, sorted(v)[len(v) // 2], rk[name]))
    print("picked row:", pick, "true best row:", idx[id(bestrow)])
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"],
                                            "random": rk["random"],
                                            "best": rk["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1])
