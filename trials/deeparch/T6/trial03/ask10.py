import sys, json
from ezr import Tbl, csv, srand, the, ranks, shuffle
from ask2 import isnum
from ask7 import choose


def load(file):
    return Tbl(csv(file))


def compare(t, idxs, reps=20, budget=12):
    y = t.cols.y[0]
    bill = lambda i: t.rows[i][y.at]
    best = min(bill(i) for i in idxs)
    res = {"picker": [], "random": [], "best": []}
    first = None
    for k in range(reps):
        srand(the.seed + k)
        order = choose(t, idxs, budget)
        p = min(order, key=bill)
        if first is None:
            first = p
        res["picker"].append(bill(p))
        res["random"].append(min(bill(i) for i in shuffle(idxs)[:budget]))
        res["best"].append(best)
    return res, first, best


def main(argv):
    t = load(argv[0])
    y = t.cols.y[0]
    idxs = [i for i, r in enumerate(t.rows) if isnum(r[y.at])]
    if len(argv) > 1:
        want = {int(a) for a in argv[1:] if a.lstrip("-").isdigit()}
        idxs = [i for i in idxs if i in want]
    res, pick, best = compare(t, idxs)
    rk = ranks(res)["ranks"]
    med = lambda v: sorted(v)[len(v) // 2]
    print("Comparing over %d repeats, %d candidate configs (lower %s is better):"
          % (len(res["best"]), len(idxs), y.name))
    print("  picker (12 labelled): median best bill %.4g, rank %d" % (med(res["picker"]), rk["picker"]))
    print("  random (12 random):   median best bill %.4g, rank %d" % (med(res["random"]), rk["random"]))
    print("  true best row:        bill %.4g, rank %d" % (best, rk["best"]))
    print("Picker's chosen row: %d (bill %s)" % (pick, t.rows[pick][y.at]))
    print("RESULT " + json.dumps({
        "ranks": {"picker": int(rk["picker"]), "random": int(rk["random"]),
                  "best": int(rk["best"])},
        "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1:])
