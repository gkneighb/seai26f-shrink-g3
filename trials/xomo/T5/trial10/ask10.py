import sys
from ezr import Tbl, csv, srand, some, the, keysort, ranks, rounded


def run(file):
    tbl = Tbl(csv(file))
    idx = {id(r): i for i, r in enumerate(tbl.rows)}
    Y = tbl.Y()
    k = 12
    reps = 20

    best_row = keysort(tbl.rows, Y)[0]
    best_y = Y(best_row)

    pick_ys, rand_ys = [], []
    pick = None
    for s in range(reps):
        srand(the.seed + s)
        lab = tbl.acquirer(k)[:k]
        top = keysort(lab, Y)[0]
        if s == 0:
            pick = idx[id(top)]
        pick_ys.append(Y(top))
        srand(the.seed + 1000 + s)
        rr = some(tbl.rows, k)
        rand_ys.append(Y(keysort(rr, Y)[0]))

    d = {"picker": pick_ys, "random": rand_ys, "best": [best_y] * reps}
    res = ranks(d)["ranks"]

    def med(t):
        t = sorted(t)
        return t[len(t) // 2]

    print("Distance to heaven (lower is better), %d repeats of %d rows:" % (reps, k))
    for name in ("picker", "random", "best"):
        print("  %-7s median %.4f  rank %d" % (name, med(d[name]), res[name]))
    print("Picker's chosen row (first run): %d, goals %s" % (
        pick, [rounded(tbl.rows[pick][c.at]) for c in tbl.cols.y]))
    print("True best row: %d" % idx[id(best_row)])

    import json
    out = {"ranks": {n: int(res[n]) for n in ("picker", "random", "best")},
           "pick": pick}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    run(sys.argv[1])
