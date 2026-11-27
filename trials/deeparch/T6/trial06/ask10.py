import sys, json
from ezr import Tbl, csv, ranks, srand, shuffle, the


def run(path):
    t = Tbl(csv(path))
    at = t.cols.y[0].at
    known = [(k, r) for k, r in enumerate(t.rows) if r[at] != "?"]
    index = {id(r): k for k, r in known}
    kt = t.clone([r for _, r in known])
    budget = the.budget
    best_val = min(r[at] for _, r in known)
    best_row = min(known, key=lambda p: p[1][at])[0]

    pick, pv, rv = None, [], []
    for trial in range(20):
        srand(the.seed + trial)
        lab = kt.acquirer(budget)[:budget]
        b = min(lab, key=lambda r: r[at])
        pv.append(b[at])
        if trial == 0:
            pick = index[id(b)]
        rs = shuffle([r for _, r in known])[:budget]
        rv.append(min(r[at] for r in rs))
    return pick, pv, rv, best_val, best_row


def main(path, picks=None):
    pick, pv, rv, bv, br = run(path)
    res = ranks({"picker": pv, "random": rv, "best": [bv] * len(pv)})
    rk = res["ranks"]
    med = lambda v: sorted(v)[len(v) // 2]
    print("Picker: chose row %d; median bill over repeats %.4g" % (pick, med(pv)))
    print("Random 12: median of best-of-12 bill %.4g" % med(rv))
    print("True best: row %d, bill %.4g" % (br, bv))
    print("Ranks (0 best, ties shared):", rk)
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"],
                                           "random": rk["random"],
                                           "best": rk["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
