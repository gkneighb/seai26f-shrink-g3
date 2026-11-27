import sys
import json
import ezr
from ezr import Tbl, csv, srand, shuffle, ranks


def load(path, pick_rows=None):
    src = list(csv(path))
    header, body = src[0], src[1:]
    idx = list(range(len(body)))
    if pick_rows:
        idx = [i for i in pick_rows if 0 <= i < len(body)]
    t = Tbl([header] + [body[i] for i in idx])
    return t, idx


def main():
    path = sys.argv[1]
    sel = [int(a) for a in sys.argv[2:]] or None
    t, idx = load(path, sel)
    pos = {id(r): k for k, r in enumerate(t.rows)}
    d2h = {id(r): t.disty(r) for r in t.rows}
    budget = ezr.the.budget
    trials = 20

    picker, rand_, best = [], [], []
    bestval = min(d2h.values())
    first_pick = None
    for k in range(trials):
        srand(ezr.the.seed + k)
        lab = t.acquirer(budget)
        top = min(lab, key=lambda r: d2h[id(r)])
        if k == 0:
            first_pick = top
        picker.append(d2h[id(top)])
        rs = shuffle(t.rows)[:budget]
        rand_.append(min(d2h[id(r)] for r in rs))
        best.append(bestval)

    res = ranks({"picker": picker, "random": rand_, "best": best})
    rk = res["ranks"]

    mean = lambda x: sum(x) / len(x)
    print("rows in pool: %d, budget: %d, trials: %d" % (len(t.rows), budget, trials))
    print("distance to heaven (lower is better), mean over trials:")
    print("  picker (acquire, <=%d labels): %.4f" % (budget, mean(picker)))
    print("  random %d rows, best of them : %.4f" % (budget, mean(rand_)))
    print("  best row in whole set        : %.4f" % bestval)
    print("ranks (0 best, ties share):", rk)
    pick = idx[pos[id(first_pick)]]
    print("picked row:", pick)
    print("RESULT " + json.dumps({
        "ranks": {"picker": rk["picker"], "random": rk["random"], "best": rk["best"]},
        "pick": pick}))


if __name__ == "__main__":
    main()
