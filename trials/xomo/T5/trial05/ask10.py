import sys, json
from ezr import Tbl, csv, srand, the, some, ranks, rounded


def load(path):
    return Tbl(csv(path))


def picker(t, budget=12):
    lab = t.acquirer(budget)
    return lab[0]


def main(path):
    t = load(path)
    idx = {id(r): i for i, r in enumerate(t.rows)}
    Y = t.Y()
    reps = 20
    pk, rd = [], []
    pick = None
    for k in range(reps):
        srand(the.seed + k)
        r = picker(t, 12)
        pk.append(Y(r))
        if k == 0:
            pick = idx[id(r)]
        srand(the.seed + 1000 + k)
        rs = some(t.rows, 12)
        rd.append(min(Y(x) for x in rs))
    bestrow = min(t.rows, key=Y)
    bs = [Y(bestrow)] * reps
    res = ranks({"picker": pk, "random": rd, "best": bs})
    rk = res["ranks"]
    med = lambda v: sorted(v)[len(v) // 2]
    print("Distance to heaven (lower is better), %d repeats of 12 labels each:" % reps)
    for name, v in (("picker", pk), ("random", rd), ("best", bs)):
        print("  %-7s median %.3f  rank %d" % (name, med(v), rk[name]))
    print("picker's chosen row (first run): %d, disty %.3f" % (pick, Y(t.rows[pick])))
    print("true best row: %d, disty %.3f" % (idx[id(bestrow)], Y(bestrow)))
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"],
                                            "random": rk["random"],
                                            "best": rk["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1])
