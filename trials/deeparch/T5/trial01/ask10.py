import sys
import ezr
from ezr import Tbl, csv, srand, shuffle, ranks


def load(path):
    return Tbl(csv(path))


def run(path):
    t = load(path)
    gi = t.cols.y[0].at
    idx = {id(r): i for i, r in enumerate(t.rows)}
    ok = [r for r in t.rows if r[gi] != "?"]
    t.rows = ok
    budget = 12
    trials = 20

    # picker: first run gives the pick; repeats give a distribution
    picks, pick_row = [], None
    for k in range(trials):
        srand(ezr.the.seed + k)
        lab = t.acquirer(budget)
        lab = [r for r in lab if r[gi] != "?"][:budget]
        b = min(lab, key=lambda r: r[gi])
        picks.append(b[gi])
        if k == 0:
            pick_row = idx[id(b)]

    # random: 12 random rows, take the cheapest, repeated
    rnd = []
    for k in range(trials):
        srand(ezr.the.seed + 1000 + k)
        s = shuffle(ok)[:budget]
        rnd.append(min(r[gi] for r in s))

    best_row = min(ok, key=lambda r: r[gi])
    best = [best_row[gi]] * trials

    res = ranks({"picker": picks, "random": rnd, "best": best})
    rk = res["ranks"]

    def med(v):
        return sorted(v)[len(v) // 2]

    print("rows:", len(ok), "budget:", budget, "repeats:", trials)
    print("picker  median bill %.4f  (rank %d)" % (med(picks), rk["picker"]))
    print("random  median bill %.4f  (rank %d)" % (med(rnd), rk["random"]))
    print("best    bill        %.4f  (rank %d)" % (best[0], rk["best"]))
    print("picked row %d with bill %.4f; true best row %d"
          % (pick_row, ok and t.rows[0][gi] * 0 + picks[0], idx[id(best_row)]))
    import json
    print("RESULT " + json.dumps({
        "ranks": {"picker": rk["picker"], "random": rk["random"],
                  "best": rk["best"]},
        "pick": pick_row}))


if __name__ == "__main__":
    run(sys.argv[1])
