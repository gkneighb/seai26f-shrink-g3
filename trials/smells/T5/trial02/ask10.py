import sys, json
from ezr import csv, Tbl, srand, some, the, ranks, show


def load(file, only=None):
    rows = list(csv(file))
    header, data = rows[0], rows[1:]
    idx = list(range(len(data)))
    if only:
        idx = [i for i in only if 0 <= i < len(data)]
    tbl = Tbl([header] + [data[i] for i in idx])
    where = {id(r): i for r, i in zip(tbl.rows, idx)}
    return tbl, where


def study(file, only=None, trials=20, budget=12):
    tbl, where = load(file, only)
    Y = tbl.Y()
    best_row = min(tbl.rows, key=Y)
    best_y = Y(best_row)
    pick_y, rand_y = [], []
    pick = None
    for k in range(trials):
        srand(the.seed + k)
        lab = tbl.acquirer(budget)
        lab = lab[:budget]
        top = min(lab, key=Y)
        if k == 0:
            pick = where[id(top)]
            first = top
        pick_y.append(Y(top))
        rr = some(tbl.rows, budget)
        rand_y.append(min(Y(r) for r in rr))
    res = ranks({"picker": pick_y, "random": rand_y,
                 "best": [best_y] * trials})
    names = [c.name for c in tbl.cols.y]
    print("Goals:", names, "(distance to heaven: lower is better)")
    print("rows considered:", len(tbl.rows))
    for n, v in (("picker", pick_y), ("random", rand_y),
                 ("best", [best_y] * trials)):
        s = sorted(v)
        print("%-7s median d2h=%.4f  min=%.4f  max=%.4f  rank=%d" %
              (n, s[len(s) // 2], s[0], s[-1], res["ranks"][n]))
    print("picked row", pick, "goals",
          [first[c.at] for c in tbl.cols.y])
    print("true best row", where[id(best_row)], "goals",
          [best_row[c.at] for c in tbl.cols.y])
    out = {"ranks": {k: int(res["ranks"][k])
                     for k in ("picker", "random", "best")},
           "pick": pick}
    print("RESULT " + json.dumps(out))


def main():
    file = sys.argv[1]
    only = [int(a) for a in sys.argv[2:]] or None
    study(file, only)


if __name__ == "__main__":
    main()
