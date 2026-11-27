import sys
from ezr import Tbl, csv, srand, the, some, ranks, rounded


def load(path):
    return Tbl(csv(path))


def pick_once(t, seed, cap=12):
    srand(seed)
    lab = t.acquirer(cap)
    return lab[0]


def rand_once(t, seed, k=12):
    srand(seed)
    s = some(t.rows, k)
    return min(s, key=t.Y())


def main(path):
    t = load(path)
    idx = {id(r): i for i, r in enumerate(t.rows)}
    Y = t.Y()
    gat = t.cols.y[0].at
    n = 20
    pickers, randoms = [], []
    first = None
    for s in range(n):
        r = pick_once(t, the.seed + s)
        if first is None:
            first = r
        pickers.append(Y(r))
        randoms.append(Y(rand_once(t, the.seed + 1000 + s)))
    bestrow = min(t.rows, key=Y)
    best = [Y(bestrow)] * n
    out = ranks({"picker": pickers, "random": randoms, "best": best})
    rk = out["ranks"]
    print("rows:", len(t.rows))
    print("picker (<=12 labels) chose row %d, bill %s" % (idx[id(first)], rounded(first[gat])))
    print("true best row %d, bill %s" % (idx[id(bestrow)], rounded(bestrow[gat])))
    print("median d2h picker %s random %s best %s" % (
        rounded(sorted(pickers)[n // 2], 3),
        rounded(sorted(randoms)[n // 2], 3),
        rounded(best[0], 3)))
    print("ranks (0 best):", rk)
    import json
    print("RESULT " + json.dumps({
        "ranks": {"picker": rk["picker"], "random": rk["random"], "best": rk["best"]},
        "pick": idx[id(first)]}))


if __name__ == "__main__":
    main(sys.argv[1])
