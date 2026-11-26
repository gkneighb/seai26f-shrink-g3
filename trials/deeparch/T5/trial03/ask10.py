import sys, json
import ezr
from ezr import Tbl, csv, srand, some, ranks, the


def load(path, only):
    src = list(csv(path))
    header, rows = src[0], src[1:]
    idx = list(range(len(rows)))
    if only:
        idx = [i for i in only if 0 <= i < len(rows)]
    gi = len(header) - 1
    idx = [i for i in idx if rows[i][gi] != "?"]
    tbl = Tbl([header] + [rows[i] for i in idx])
    pos = {id(tbl.rows[k]): idx[k] for k in range(len(idx))}
    return tbl, pos


def main(path, only):
    tbl, pos = load(path, only)
    reps, budget = 20, 12
    Y = tbl.Y()
    best = min(Y(r) for r in tbl.rows)
    best_row = min(tbl.rows, key=Y)

    picker, rand_, pick = [], [], None
    for k in range(reps):
        srand(the.seed + k)
        lab = tbl.acquirer(budget)
        top = min(lab[:budget], key=Y)
        if k == 0:
            pick = pos[id(top)]
        picker.append(Y(top))
        rand_.append(min(Y(r) for r in some(tbl.rows, budget)))
    bests = [best] * reps

    out = ranks({"picker": picker, "random": rand_, "best": bests})
    rk = out["ranks"]
    mean = lambda t: sum(t) / len(t)
    print("rows:", len(tbl.rows), "budget:", budget, "reps:", reps)
    print("distance to heaven (lower is better), mean over reps:")
    print("  picker %.4f  random %.4f  best %.4f" %
          (mean(picker), mean(rand_), best))
    print("picked row", pick, "goal", tbl.rows[[pos[id(r)] for r in tbl.rows].index(pick)][-1],
          "| true best row", pos[id(best_row)], "goal", best_row[-1])
    print("ranks:", rk)
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"],
                                            "random": rk["random"],
                                            "best": rk["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    only = [int(a) for a in sys.argv[2:]]
    main(sys.argv[1], only)
