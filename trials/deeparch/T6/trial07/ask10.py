import sys, json
from ezr import Tbl, csv, srand, the, ranks, some


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def main(path, picks):
    srand(the.seed)
    tbl = Tbl(csv(path))
    yc = tbl.cols.y[0].at
    idx = {id(r): i for i, r in enumerate(tbl.rows)}
    good = [r for r in tbl.rows if is_num(r[yc])]
    sub = tbl.clone(good)
    trials = 20
    budget = 12

    picker, pick_row = [], None
    for t in range(trials):
        lab = sub.acquirer(budget)[:budget]
        b = min(lab, key=lambda r: r[yc])
        picker.append(b[yc])
        if t == 0:
            pick_row = idx[id(min(lab, key=lambda r: r[yc]))]

    rnd = []
    for _ in range(trials):
        s = some(good, budget)
        rnd.append(min(r[yc] for r in s))

    bestrow = min(good, key=lambda r: r[yc])
    best = [bestrow[yc]] * trials

    res = ranks({"picker": picker, "random": rnd, "best": best})
    rk = res["ranks"]
    mean = lambda l: sum(l) / len(l)
    print("Mean cheapest bill found (lower is better):")
    print("picker (<=12 looks): %.4g" % mean(picker))
    print("12 random configs: %.4g" % mean(rnd))
    print("cheapest ever seen (row %d): %.4g" % (idx[id(bestrow)], bestrow[yc]))
    print("Ranks (0 best, ties share): picker=%d random=%d best=%d"
          % (rk["picker"], rk["random"], rk["best"]))
    print("Picker chose row %d" % pick_row)
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"],
                                            "random": rk["random"],
                                            "best": rk["best"]},
                                  "pick": pick_row}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
