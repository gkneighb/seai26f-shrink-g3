import sys, json
from ezr import Tbl, csv, ranks, srand, some
from ask7 import pick_rows


def compare(t):
    y = t.cols.y[0].at
    lab, picks = pick_rows(t)
    cand = [i for i, r in enumerate(t.rows) if r[y] != "?"]
    srand(987654321)
    rnd = some(cand, 12)
    bills = lambda idx: [t.rows[i][y] for i in idx]
    best_i = min(cand, key=lambda i: t.rows[i][y])
    d = {"picker": bills(lab), "random": bills(rnd), "best": [t.rows[best_i][y]]}
    rk = ranks(d)["ranks"]
    return rk, picks[0] if picks else None, lab, rnd, best_i, d


def main(path, picks=None):
    t = Tbl(csv(path))
    rk, pick, lab, rnd, best_i, d = compare(t)
    med = lambda v: sorted(v)[len(v) // 2]
    print("Picker (12 rows labelled): best bill %s, median %s, rows %s"
          % (min(d["picker"]), med(d["picker"]), sorted(lab)))
    print("Random 12: best bill %s, median %s, rows %s"
          % (min(d["random"]), med(d["random"]), sorted(rnd)))
    print("Cheapest config ever seen: row %d, bill %s" % (best_i, d["best"][0]))
    print("Ranks (0 is best, ties share a rank): %s" % rk)
    print("RESULT " + json.dumps({"ranks": {k: rk[k] for k in ("picker", "random", "best")},
                                  "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
