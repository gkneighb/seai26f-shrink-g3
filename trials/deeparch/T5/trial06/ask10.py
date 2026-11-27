import sys, json
import ezr
from ezr import Tbl, csv, srand, some, ranks


def load(path):
    return Tbl(csv(path))


def pick_once(tbl, seed, budget=12):
    srand(seed)
    lab = tbl.acquirer(budget)
    return lab[0]


def main(path):
    tbl = load(path)
    rows = tbl.rows
    idx = {id(r): i for i, r in enumerate(rows)}
    g = tbl.cols.y[0].at
    val = lambda r: r[g]
    trials = 20
    picks, rands = [], []
    first_pick = None
    for t in range(trials):
        r = pick_once(tbl, 1000 + t)
        if first_pick is None:
            first_pick = idx[id(r)]
        picks.append(val(r))
        srand(5000 + t)
        rr = some(list(range(len(rows))), 12)
        rands.append(min(val(rows[j]) for j in rr))
    best_i = min(range(len(rows)), key=lambda j: val(rows[j]))
    best = val(rows[best_i])
    res = ranks({"picker": picks, "random": rands, "best": [best] * trials})
    rk = res["ranks"]
    print("goal: %s (lower is better)" % tbl.cols.names[g])
    print("rows: %d, budget 12 labels, %d repeated trials" % (len(rows), trials))
    print("picker  median bill: %s (first pick row %d, bill %s)" %
          (sorted(picks)[trials // 2], first_pick, val(rows[first_pick])))
    print("random  median best-of-12 bill: %s" % sorted(rands)[trials // 2])
    print("best    bill (row %d): %s" % (best_i, best))
    print("ranks:", rk)
    print("RESULT " + json.dumps({
        "ranks": {"picker": rk["picker"], "random": rk["random"],
                  "best": rk["best"]},
        "pick": first_pick}))


if __name__ == "__main__":
    main(sys.argv[1])
