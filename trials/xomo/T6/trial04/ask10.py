import sys, json
from ezr import Tbl, csv, show, srand, some, ranks, rounded
import ask7


def labelled(t, r):
    return all(r[y.at] != "?" for y in t.cols.y)


def main(path, trials=20):
    t = Tbl(csv(path))
    ok = [i for i, r in enumerate(t.rows) if labelled(t, r)]
    d = {i: t.disty(t.rows[i]) for i in ok}
    best_i = min(ok, key=lambda i: (d[i], i))

    srand(1)
    picker, rnd = [], []
    pick = None
    for k in range(trials):
        labs, picks, _ = ask7.run(path)
        if k == 0:
            pick = picks[0]
        picker.append(d[picks[0]] if picks[0] in d else float("inf"))
        s = some(ok, 12)
        rnd.append(min(d[i] for i in s))
    bestv = [d[best_i]] * trials

    res = ranks({"picker": picker, "random": rnd, "best": bestv})
    rk = res["ranks"]

    def med(x):
        return sorted(x)[len(x) // 2]

    print("Distance to heaven (0 = ideal) over %s, %d runs each"
          % (", ".join(y.name for y in t.cols.y), trials))
    print("Picker (<=12 labelled rows): median %s; chosen row %d (d2h=%s)"
          % (show(med(picker)), pick, show(d[pick])))
    print("Random 12 (best of 12 picked at random): median %s" % show(med(rnd)))
    print("True best row: %d (d2h=%s)" % (best_i, show(d[best_i])))
    print("Ranks (0 = best, ties share a rank): picker=%d random=%d best=%d"
          % (rk["picker"], rk["random"], rk["best"]))
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"],
                                            "random": rk["random"],
                                            "best": rk["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1])
