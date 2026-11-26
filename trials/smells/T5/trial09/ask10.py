import sys, json
from ezr import Tbl, csv, the, srand, some, keysort, ranks, rounded


def load(path):
    return Tbl(csv(path))


def pick_once(t, idx):
    lab = t.acquirer(the.budget)
    assert len(lab) <= 12
    return idx[id(lab[0])]


def random_once(t, idx):
    s = some(t.rows, 12)
    return idx[id(keysort(s, t.Y())[0])]


def main(path):
    srand(the.seed)
    t = load(path)
    idx = {id(r): i for i, r in enumerate(t.rows)}
    Y = t.Y()
    trials = 20
    pickers, randoms = [], []
    first = None
    for k in range(trials):
        p = pick_once(t, idx)
        if first is None:
            first = p
        pickers.append(Y(t.rows[p]))
        randoms.append(Y(t.rows[random_once(t, idx)]))
    best_row = keysort(t.rows, Y)[0]
    best = Y(best_row)
    bests = [best] * trials
    r = ranks({"picker": pickers, "random": randoms, "best": bests})["ranks"]

    def med(v):
        return sorted(v)[len(v) // 2]
    print("rows:", len(t.rows), "goals:", [c.name for c in t.cols.y])
    print("distance to heaven (lower is better), median over %d trials" % trials)
    print("  picker (12 labels): %s" % rounded(med(pickers), 3))
    print("  random 12         : %s" % rounded(med(randoms), 3))
    print("  true best row %d   : %s" % (idx[id(best_row)], rounded(best, 3)))
    print("picked row:", first)
    print("ranks:", r)
    print("RESULT " + json.dumps({"ranks": {"picker": r["picker"],
                                            "random": r["random"],
                                            "best": r["best"]},
                                  "pick": first}))


if __name__ == "__main__":
    main(sys.argv[1])
