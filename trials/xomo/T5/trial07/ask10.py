import sys, json
from ezr import *
import ezr


def load(path):
    return Tbl(csv(path))


def run(path):
    tbl = load(path)
    idx = {id(r): i for i, r in enumerate(tbl.rows)}
    Y = tbl.Y()
    trials = 20
    srand(the.seed)
    cap = min(12, len(tbl.rows))
    picks, rand_res, pick_res = [], [], []
    for _ in range(trials):
        lab = tbl.acquirer(cap)
        lab = lab[:cap]
        b = keysort(lab, Y)[0]
        picks.append(b)
        pick_res.append(Y(b))
        rs = some(tbl.rows, cap)
        rand_res.append(min(Y(r) for r in rs))
    best = min(tbl.rows, key=Y)
    best_res = [Y(best)] * trials
    d = {"picker": pick_res, "random": rand_res, "best": best_res}
    r = ranks(d)
    print("Mean distance-to-heaven (lower is better), %d repeats:" % trials)
    for k, v in d.items():
        print("  %-7s median %.4f  mean %.4f  rank %d" %
              (k, sorted(v)[len(v) // 2], sum(v) / len(v), r["ranks"][k]))
    print("picker chose row", idx[id(picks[0])],
          "; true best row", idx[id(best)])
    out = {"ranks": {k: int(r["ranks"][k]) for k in d},
           "pick": idx[id(picks[0])]}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    run(sys.argv[1])
