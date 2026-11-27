import sys, json
from ezr import Tbl, csv, srand, the, shuffle, ranks

BUDGET = 12
REPS = 20


def main(path):
    t = Tbl(csv(path))
    rows = t.rows
    idx = {id(r): i for i, r in enumerate(rows)}
    orig = Tbl.disty

    def score(r):
        if any(r[c.at] == "?" for c in t.cols.y):
            return float("inf")
        return orig(t, r)

    t.disty = score
    known = [i for i, r in enumerate(rows) if score(r) != float("inf")]
    best_i = min(known, key=lambda i: (score(rows[i]), i))
    best_d = score(rows[best_i])

    pick = None
    pk, rd = [], []
    for k in range(REPS):
        srand(the.seed + k)
        lab = t.acquirer(BUDGET)[:BUDGET]
        b = min(lab, key=score)
        pk.append(score(b))
        if k == 0:
            pick = idx[id(b)]
        srand(the.seed + 1000 + k)
        smp = shuffle(known)[:BUDGET]
        rd.append(min(score(rows[i]) for i in smp))

    d = {"picker": pk, "random": rd, "best": [best_d] * REPS}
    rk = ranks(d)["ranks"]
    med = lambda v: sorted(v)[len(v) // 2]
    print("Distance to heaven (lower is better), median over %d repeats:" % REPS)
    for k in ("picker", "random", "best"):
        print("  %-7s median %.4f  rank %d" % (k, med(d[k]), rk[k]))
    print("True best row: %d (d2h %.4f)" % (best_i, best_d))
    print("Picker's chosen row: %d (d2h %.4f)" % (pick, score(rows[pick])))
    return {"ranks": {k: int(rk[k]) for k in ("picker", "random", "best")},
            "pick": pick}


if __name__ == "__main__":
    res = main(sys.argv[1])
    print("RESULT " + json.dumps(res))
