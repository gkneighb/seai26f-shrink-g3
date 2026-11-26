import sys, json
from ezr import Tbl, csv, srand, the, some, ranks, rounded


def main(path, picks=None):
    tbl = Tbl(csv(path))
    ys = tbl.cols.y
    valid = [i for i, r in enumerate(tbl.rows)
             if all(r[y.at] != "?" for y in ys)]
    if not valid:
        print("No scored plans.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    vrows = [tbl.rows[i] for i in valid]
    idx = {id(r): i for i, r in zip(valid, vrows)}
    d2h = {i: tbl.disty(tbl.rows[i]) for i in valid}
    best_i = min(valid, key=lambda i: (d2h[i], i))
    sub = tbl.clone(vrows)
    budget = min(12, len(vrows))

    trials = 20
    pk, rd = [], []
    pick = None
    for t in range(trials):
        srand(the.seed + t)
        lab = sub.acquirer(budget)[:budget]
        ch = min((idx[id(r)] for r in lab), key=lambda i: (d2h[i], i))
        if t == 0:
            pick = ch
        pk.append(d2h[ch])
        smp = some(valid, budget)
        rd.append(min(d2h[i] for i in smp))
    bs = [d2h[best_i]] * trials

    res = ranks({"picker": pk, "random": rd, "best": bs})
    rk = res["ranks"]
    mean = lambda v: sum(v) / len(v)
    print("Distance to heaven over all goals (0 is best), %d trials each:" % trials)
    print("picker (<=%d rows labelled): mean %s, pick row %d (%s)"
          % (budget, rounded(mean(pk), 3), pick, rounded(d2h[pick], 3)))
    print("random %d rows, best of them: mean %s" % (budget, rounded(mean(rd), 3)))
    print("true best row %d: %s" % (best_i, rounded(d2h[best_i], 3)))
    print("Ranks (0 best, ties share): %s" % rk)
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"],
                                           "random": rk["random"],
                                           "best": rk["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
