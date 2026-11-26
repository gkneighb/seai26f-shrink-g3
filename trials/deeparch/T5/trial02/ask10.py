import sys
from ezr import Tbl, csv, ranks, srand, some, adds, the


def load(path):
    return Tbl(csv(path))


def goal_of(tbl):
    return tbl.cols.y[0].at


def pick_once(tbl, g, budget=12):
    lab = tbl.acquirer(budget)
    lab = [r for r in lab if isinstance(r[g], (int, float))]
    return min(lab, key=lambda r: r[g])


def main(path):
    tbl = load(path)
    g = goal_of(tbl)
    rows = [r for r in tbl.rows if isinstance(r[g], (int, float))]
    index = {id(r): i for i, r in enumerate(tbl.rows)}
    trials = 20

    srand(the.seed)
    first = pick_once(tbl, g)
    pick = index[id(first)]
    picks = [first[g]]
    for k in range(1, trials):
        srand(the.seed + k)
        picks.append(pick_once(tbl, g)[g])

    rnd = []
    for k in range(trials):
        srand(the.seed + 1000 + k)
        rnd.append(min(r[g] for r in some(rows, 12)))

    best = min(r[g] for r in rows)
    res = ranks({"picker": picks, "random": rnd, "best": [best] * trials})
    rk = res["ranks"]

    med = lambda t: sorted(t)[len(t) // 2]
    print("bill (lower is better), %d repeats" % trials)
    print("picker median %.4g, random-12 median %.4g, true best %.4g"
          % (med(picks), med(rnd), best))
    print("chosen row %d with bill %.4g" % (pick, first[g]))
    print("ranks:", rk)
    import json
    print("RESULT " + json.dumps({
        "ranks": {"picker": rk["picker"], "random": rk["random"],
                  "best": rk["best"]},
        "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1])
