import sys
import ezr
from ezr import Tbl, csv, srand, some, keysort, ranks, rounded


def run(path):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    index = {id(r): i for i, r in enumerate(rows)}
    Y = tbl.Y()
    d2h = {id(r): Y(r) for r in rows}
    best_row = min(rows, key=lambda r: d2h[id(r)])
    best = d2h[id(best_row)]
    budget = 12
    trials = 20

    pick = None
    pk, rd = [], []
    for t in range(trials):
        srand(ezr.the.seed + t)
        lab = tbl.acquirer(budget)[:budget]
        top = min(lab, key=lambda r: d2h[id(r)])
        if t == 0:
            pick = index[id(top)]
        pk.append(d2h[id(top)])
        smp = some(rows, budget)
        rd.append(min(d2h[id(r)] for r in smp))

    res = ranks({"picker": pk, "random": rd, "best": [best] * trials})
    rk = res["ranks"]

    print("rows:", len(rows), "labels per method:", budget, "trials:", trials)
    print("distance to heaven (lower is better), median over trials:")
    for name, v in (("picker", pk), ("random", rd), ("best", [best] * trials)):
        s = sorted(v)
        print("  %-7s median %s  rank %d" % (name, rounded(s[len(s) // 2], 3), rk[name]))
    print("picker chose row", pick, "with d2h", rounded(d2h[id(rows[pick])], 3))
    print("true best row", index[id(best_row)], "with d2h", rounded(best, 3))
    print("RESULT " + __import__("json").dumps({
        "ranks": {"picker": rk["picker"], "random": rk["random"], "best": rk["best"]},
        "pick": pick}))


if __name__ == "__main__":
    run(sys.argv[1])
