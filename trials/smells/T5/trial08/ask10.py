import sys, json
from ezr import Tbl, csv, srand, shuffle, ranks, the, rounded


def load(path):
    return Tbl(csv(path))


def picker(t, cap):
    lab = t.acquirer(cap)          # labels at most `cap` rows, best first
    return lab[0]


def main(path):
    t = load(path)
    rows = t.rows
    index = {id(r): i for i, r in enumerate(rows)}
    cap = 12
    d = t.disty
    best_row = min(rows, key=d)
    best_d = d(best_row)

    trials = 20
    P, R = [], []
    pick = None
    for k in range(trials):
        srand(the.seed + k)
        p = picker(t, cap)
        if pick is None:
            pick = index[id(p)]
        P.append(d(p))
        srand(the.seed + 1000 + k)
        r = shuffle(rows)[:cap]
        R.append(min(d(x) for x in r))
    B = [best_d] * trials

    res = ranks({"picker": P, "random": R, "best": B})
    rk = res["ranks"]

    mean = lambda x: sum(x) / len(x)
    print("Distance to heaven (0 = best), over %d trials:" % trials)
    print("  picker (<=12 labels): mean %.4f" % mean(P))
    print("  random 12:            mean %.4f" % mean(R))
    print("  best in codebase:     %.4f (row %d)" % (best_d, index[id(best_row)]))
    print("Ranks (0 best):", rk)
    print("Picked row:", pick)
    print("RESULT " + json.dumps({
        "ranks": {"picker": rk["picker"], "random": rk["random"], "best": rk["best"]},
        "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1])
