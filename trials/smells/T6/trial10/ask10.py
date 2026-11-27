import sys, json
from ezr import Tbl, csv, srand, some, ranks
from ask7 import pick


def usable(t, r):
    return all(r[c.at] != "?" for c in t.cols.y)


def main():
    path = sys.argv[1]
    t = Tbl(csv(path))
    ok = [i for i, r in enumerate(t.rows) if usable(t, r)]
    d = {i: t.disty(t.rows[i]) for i in ok}

    cands = [i for i in pick(path, None, 12) if i in d][:12]
    if not cands:
        cands = ok[:12]
    chosen = min(cands, key=lambda i: (d[i], i))
    pv = d[chosen]

    bi = min(ok, key=lambda i: (d[i], i))
    bv = d[bi]

    srand(1234567891)
    trials = 20
    rv = []
    for _ in range(trials):
        s = some(ok, 12)
        rv.append(min(d[i] for i in s))

    res = ranks({"picker": [pv] * trials, "random": rv, "best": [bv] * trials})
    rk = res["ranks"]

    print("Distance to ideal (0 = both smells, lower is better):")
    print(" picker's choice: row %d, %.4f (looked at goals of %d rows)" % (chosen, pv, len(cands)))
    print(" random 12 (best of 12, mean of %d draws): %.4f" % (trials, sum(rv) / len(rv)))
    print(" true best in codebase: row %d, %.4f" % (bi, bv))
    print("Ranks (0 = best, ties share): %s" % rk)
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"], "random": rk["random"],
                                            "best": rk["best"]}, "pick": chosen}))


if __name__ == "__main__":
    main()
