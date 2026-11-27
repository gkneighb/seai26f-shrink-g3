import sys, json
from ezr import Tbl, csv, srand, the, some, keysort, ranks, show


def run(file, trials=20):
    t = Tbl(csv(file))
    srand(the.seed)
    idx = {id(r): i for i, r in enumerate(t.rows)}
    Y = t.Y()
    ycols = [c.at for c in t.cols.y]
    cap = 12

    # picker: active learning, at most 12 labelled rows
    picks, pvals = [], []
    for _ in range(trials):
        lab = t.acquirer(cap)
        assert len(lab) <= cap
        b = lab[0]
        picks.append(b)
        pvals.append(Y(b))

    # random: best of 12 random rows
    rvals, rrows = [], []
    for _ in range(trials):
        b = keysort(some(t.rows, cap), Y)[0]
        rrows.append(b)
        rvals.append(Y(b))

    # true best row in the whole codebase
    best = keysort(t.rows, Y)[0]
    bval = Y(best)
    bvals = [bval] * trials

    res = ranks({"picker": pvals, "random": rvals, "best": bvals})
    rk = res["ranks"]

    def med(v):
        return sorted(v)[len(v) // 2]

    print("rows:", len(t.rows), "goals:", [c.name for c in t.cols.y])
    print("distance to heaven (lower is better), median over %d trials:" % trials)
    print("  picker (12 labels): %s" % show(med(pvals)))
    print("  random 12:          %s" % show(med(rvals)))
    print("  true best:          %s" % show(bval))
    print("best row %d goals %s" % (idx[id(best)], show([best[a] for a in ycols])))
    print("picked row %d goals %s" % (idx[id(picks[0])],
                                      show([picks[0][a] for a in ycols])))
    print("ranks (0 best):", rk)

    out = {"ranks": {"picker": rk["picker"], "random": rk["random"],
                     "best": rk["best"]},
           "pick": idx[id(picks[0])]}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: script.py file.csv [row numbers]")
    run(sys.argv[1])
