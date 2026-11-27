import sys, json
from ezr import csv, Tbl, ranks, some


def main(argv):
    full = Tbl(csv(argv[0]))
    y = full.cols.y[0].at
    idx = {id(r): i for i, r in enumerate(full.rows)}
    if len(argv) > 1:
        keep = {int(a) for a in argv[1:]}
        cand = [r for i, r in enumerate(full.rows) if i in keep]
    else:
        cand = list(full.rows)
    pool = [r for r in cand if r[y] != "?"]
    tbl = full.clone(pool)
    lab = tbl.acquirer(12)
    picker = [r[y] for r in lab]
    pick = idx[id(min(lab, key=lambda r: (r[y], idx[id(r)])))]
    rnd = some(pool, 12)
    random_ = [r[y] for r in rnd]
    bestrow = min(pool, key=lambda r: (r[y], idx[id(r)]))
    best = [bestrow[y]]
    out = ranks({"picker": picker, "random": random_, "best": best})["ranks"]
    med = lambda t: sorted(t)[len(t) // 2]
    print("Picker (12 labels): best bill %.4g, median %.4g (row %d)"
          % (min(picker), med(picker), pick))
    print("Random 12: best bill %.4g, median %.4g" % (min(random_), med(random_)))
    print("Cheapest ever seen: %.4g (row %d)" % (best[0], idx[id(bestrow)]))
    print("Ranks (0 best, ties shared): picker=%d random=%d best=%d"
          % (out["picker"], out["random"], out["best"]))
    print("RESULT " + json.dumps({"ranks": {"picker": out["picker"],
                                            "random": out["random"],
                                            "best": out["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1:])
