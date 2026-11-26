import sys, json
from ezr import Tbl, csv, shuffle, srand, ranks
from ask7 import choose, isnum, load


def main():
    tbl = load(sys.argv[1])
    n = len(tbl.rows)
    y = tbl.cols.y[0]
    if len(sys.argv) > 2:
        cand = [int(a) for a in sys.argv[2:] if 0 <= int(a) < n]
    else:
        cand = list(range(n))
    cand = [i for i in cand if isnum(tbl.rows[i][y.at])]
    if not cand:
        print("No rows with a known bill.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": None}))
        return

    seen = choose(tbl, cand)
    ranked = sorted(seen, key=lambda i: (seen[i], i))
    pick = ranked[0]
    picker_vals = [seen[i] for i in ranked]

    srand(7654321)
    rnd = shuffle(cand)[:12]
    rnd_vals = [tbl.rows[i][y.at] for i in rnd]

    best = min(cand, key=lambda i: (tbl.rows[i][y.at], i))
    best_val = tbl.rows[best][y.at]

    res = ranks({"picker": picker_vals, "random": rnd_vals, "best": [best_val]})
    rk = res["ranks"]

    def med(t):
        t = sorted(t)
        return t[len(t) // 2]

    print("Comparing three ways of choosing (%s, lower is better)" % y.name)
    print("picker (looked at %d bills): pick row %d, bill=%s, best %s, median of twelve %s"
          % (len(seen), pick, seen[pick], picker_vals[0], med(picker_vals)))
    print("random 12: best bill %s, median %s" % (min(rnd_vals), med(rnd_vals)))
    print("cheapest ever seen: row %d, bill=%s" % (best, best_val))
    print("ranks (0 is best, ties share a rank): %s" % rk)
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"], "random": rk["random"],
                                            "best": rk["best"]}, "pick": pick}))


if __name__ == "__main__":
    main()
