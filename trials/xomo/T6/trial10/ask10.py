import sys, json
from ezr import Tbl, csv, ranks, srand, the, some, shuffle


def main(path, rows_wanted=None):
    src = list(csv(path))
    header, data = src[0], src[1:]
    probe = Tbl([header])
    yat = [y.at for y in probe.cols.y]
    keep = [i for i, r in enumerate(data) if all(r[a] != "?" for a in yat)]
    tbl = Tbl([header] + [data[i] for i in keep])
    orig = {id(r): keep[j] for j, r in enumerate(tbl.rows)}
    d2h = {id(r): tbl.disty(r) for r in tbl.rows}

    trials = 20
    budget = 12
    pick_scores, rand_scores = [], []
    pick_row = None
    for t in range(trials):
        srand(the.seed + t)
        lab = tbl.acquirer(budget)
        assert len(lab) <= budget
        top = min(lab, key=lambda r: d2h[id(r)])
        pick_scores.append(d2h[id(top)])
        if t == 0:
            pick_row = orig[id(top)]
        rs = some(tbl.rows, budget)
        rand_scores.append(min(d2h[id(r)] for r in rs))
    best = min(d2h.values())
    best_row = min(tbl.rows, key=lambda r: d2h[id(r)])
    best_scores = [best] * trials

    res = ranks({"picker": pick_scores, "random": rand_scores,
                 "best": best_scores})["ranks"]

    def mean(t):
        return sum(t) / len(t)

    print("Distance to heaven (lower is better), %d repeats each:" % trials)
    print("  picker (<=12 labelled rows): mean %.4f" % mean(pick_scores))
    print("  best of 12 random rows:      mean %.4f" % mean(rand_scores))
    print("  true best row (row %d):      %.4f" % (orig[id(best_row)], best))
    print("Ranks (0 best, ties share): %s" % res)
    print("Picker chose row %d" % pick_row)
    print("RESULT " + json.dumps({"ranks": {"picker": res["picker"],
                                            "random": res["random"],
                                            "best": res["best"]},
                                  "pick": pick_row}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
