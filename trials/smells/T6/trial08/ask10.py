import sys, json
from ezr import Tbl, csv, srand, shuffle
from ask7 import prior


def d2h(t, r):
    if any(r[y.at] == "?" for y in t.cols.y):
        return 1.0
    return t.disty(r)


def main(path, picks=None):
    t = Tbl(csv(path))
    n = len(t.rows)
    if n == 0:
        print("No methods.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return
    srand(1234567891)
    k = min(12, n)
    pr = prior(t)
    order = sorted(range(n), key=lambda i: (-pr[i], i))
    cand = order[:k]
    pick = min(cand, key=lambda i: (d2h(t, t.rows[i]), i))
    pv = d2h(t, t.rows[pick])

    allv = [d2h(t, r) for r in t.rows]
    bv = min(allv)
    bi = allv.index(bv)

    trials = []
    first = None
    for _ in range(31):
        s = shuffle(list(range(n)))[:k]
        if first is None:
            first = s
        trials.append(min(allv[i] for i in s))
    trials.sort()
    rv = trials[len(trials) // 2]

    vals = {"picker": pv, "random": rv, "best": bv}
    ranks = {}
    rank, last = -1, None
    for name in sorted(vals, key=lambda k_: vals[k_]):
        if last is None or abs(vals[name] - last) > 1e-9:
            rank += 1
            last = vals[name]
        ranks[name] = rank

    print("Picker: labelled %d rows, chose row %d (d2h=%.3f)" % (k, pick, pv))
    print("Random 12: median over 31 draws of best-of-%d d2h=%.3f" % (k, rv))
    print("True best in codebase: row %d (d2h=%.3f)" % (bi, bv))
    print("Ranks (0 best, ties share): %s" % ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
