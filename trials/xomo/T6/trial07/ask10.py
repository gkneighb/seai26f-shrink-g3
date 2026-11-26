import sys, json
from ezr import Tbl, csv, srand, shuffle
from ask7 import select, isnum


def analyse(path, trials=200):
    tbl = Tbl(csv(path))
    ys = [c.at for c in tbl.cols.y]
    ok = [i for i, r in enumerate(tbl.rows) if all(isnum(r[a]) for a in ys)]
    d = {i: tbl.disty(tbl.rows[i]) for i in ok}
    if not d:
        return None
    labelled, _ = select(path)
    pool = [i for i in labelled if i in d] or ok[:1]
    pick = min(pool, key=lambda i: (d[i], i))
    srand(1234567891)
    bests = []
    for _ in range(trials):
        s = shuffle(ok)[:12]
        bests.append(min(d[i] for i in s))
    bests.sort()
    rand_val = bests[len(bests) // 2]
    best_i = min(ok, key=lambda i: (d[i], i))
    vals = list(d.values())
    m = sum(vals) / len(vals)
    sd = (sum((v - m) ** 2 for v in vals) / max(1, len(vals))) ** 0.5
    eps = 0.35 * sd
    items = sorted([("picker", d[pick]), ("random", rand_val), ("best", d[best_i])],
                   key=lambda t: t[1])
    ranks, rank, base = {}, 0, None
    for name, v in items:
        if base is None:
            base = v
        elif v - base > eps:
            rank += 1
            base = v
        ranks[name] = rank
    return pick, d[pick], rand_val, best_i, d[best_i], ranks, eps


def main(path, picks=None):
    res = analyse(path)
    if res is None:
        print("No fully labelled rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    pick, dp, dr, bi, db, ranks, eps = res
    print("Distance to heaven (lower is better); ties judged within %.4f" % eps)
    print("Picker (goals of at most 12 rows seen): row %d, d2h=%.4f" % (pick, dp))
    print("Random 12 (best of the twelve, median over many draws): d2h=%.4f" % dr)
    print("True best plan: row %d, d2h=%.4f" % (bi, db))
    print("Ranks (0 best, shared when indistinguishable): %s" % ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
