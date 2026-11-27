import sys, json
import ezr
from ezr import Tbl, csv, srand, shuffle, ranks, rounded


def load(path, subset=None):
    rows = list(csv(path))
    header, body = rows[0], rows[1:]
    idx = list(range(len(body)))
    if subset:
        idx = [i for i in subset if 0 <= i < len(body)]
    sel = [body[i] for i in idx]
    where = {id(r): i for r, i in zip(sel, idx)}
    return Tbl([header] + sel), where


def main():
    path = sys.argv[1]
    subset = [int(a) for a in sys.argv[2:]] or None
    tbl, where = load(path, subset)
    budget = 12
    runs = 20
    d = tbl.disty
    best_row = min(tbl.rows, key=d)
    best_d = d(best_row)

    picker, rand, pick = [], [], None
    for k in range(runs):
        srand(1000 + k)
        lab = tbl.acquirer(budget)[:]
        lab = lab[:budget]
        top = min(lab, key=d)
        picker.append(d(top))
        if k == 0:
            pick = where[id(top)]
        srand(5000 + k)
        r = shuffle(tbl.rows)[:budget]
        rand.append(min(d(x) for x in r))

    res = ranks({"picker": picker, "random": rand, "best": [best_d] * runs})
    rk = res["ranks"]

    def med(t):
        t = sorted(t)
        return t[len(t) // 2]

    print("Distance to heaven (0 = best), lower is better; %d repeats each" % runs)
    print("picker (<=12 labels) median: %s" % rounded(med(picker), 3))
    print("random 12 median:            %s" % rounded(med(rand), 3))
    print("best row in codebase:        %s (row %d)" % (rounded(best_d, 3), where[id(best_row)]))
    print("picked row: %d" % pick)
    print("ranks (0 = best):", rk)
    out = {"ranks": {"picker": rk["picker"], "random": rk["random"], "best": rk["best"]},
           "pick": pick}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
