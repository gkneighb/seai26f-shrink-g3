import sys
import json
from ezr import Tbl, csv, srand, the, shuffle, ranks, adds


def load(file, subset=None):
    src = list(csv(file))
    header, data = src[0], src[1:]
    idx = list(range(len(data))) if not subset else [i for i in subset if 0 <= i < len(data)]
    t = Tbl([header] + [data[i] for i in idx])
    where = {id(r): idx[k] for k, r in enumerate(t.rows)}
    return t, where


def picker(t, cap):
    lab = t.acquirer(cap)
    return lab[0], len(lab)


def main(file, subset=None):
    t, where = load(file, subset)
    y = t.cols.y[0].at
    cap = the.budget
    reps = 20
    base = the.seed

    pick_vals, rand_vals = [], []
    pick_row = None
    for k in range(reps):
        srand(base + k)
        r, n = picker(t, cap)
        assert n <= cap
        if pick_row is None:
            pick_row = where[id(r)]
        pick_vals.append(r[y])
        srand(base + 1000 + k)
        rs = shuffle(t.rows)[:cap]
        rand_vals.append(min(x[y] for x in rs))
    best_val = min(r[y] for r in t.rows)
    best_row = [where[id(r)] for r in t.rows if r[y] == best_val][0]
    best_vals = [best_val] * reps

    res = ranks({"picker": pick_vals, "random": rand_vals, "best": best_vals})
    rk = res["ranks"]

    print("Goal: Aws-theano- (bill, lower is better); %d rows, budget %d" % (len(t.rows), cap))
    for name, v in (("picker", pick_vals), ("random", rand_vals), ("best", best_vals)):
        s = sorted(v)
        print("%-7s rank %d  median %.4g  min %.4g  max %.4g" % (
            name, rk[name], s[len(s) // 2], s[0], s[-1]))
    print("picker chose row %d (bill %.4g); true best row %d (bill %.4g)" % (
        pick_row, pick_vals[0], best_row, best_val))
    print("RESULT " + json.dumps({
        "ranks": {"picker": rk["picker"], "random": rk["random"], "best": rk["best"]},
        "pick": pick_row}))


if __name__ == "__main__":
    sub = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(sys.argv[1], sub)
