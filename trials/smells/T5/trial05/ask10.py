import sys, json
import ezr
from ezr import Tbl, csv, srand, shuffle, ranks, the, rounded


def load(path):
    return Tbl(csv(path))


def picker_run(tbl, seed, budget):
    srand(seed)
    lab = tbl.acquirer(budget)
    return lab[0], len(lab)


def random_run(tbl, seed, budget):
    srand(seed)
    rows = shuffle(tbl.rows)[:budget]
    return min(rows, key=tbl.Y())


def main(path):
    tbl = load(path)
    n = len(tbl.rows)
    budget = min(12, n)
    the.budget = budget
    index = {id(r): i for i, r in enumerate(tbl.rows)}
    Y = tbl.Y()
    trials = 20
    base = the.seed

    pick_row, used = picker_run(tbl, base, budget)
    pick = index[id(pick_row)]

    picker_scores, random_scores = [], []
    for t in range(trials):
        r, _ = picker_run(tbl, base + t, budget)
        picker_scores.append(Y(r))
        random_scores.append(Y(random_run(tbl, base + 1000 + t, budget)))
    best_row = min(tbl.rows, key=Y)
    best_score = Y(best_row)
    best_scores = [best_score] * trials

    res = ranks({"picker": picker_scores, "random": random_scores,
                 "best": best_scores})
    rk = res["ranks"]

    names = tbl.cols.names
    print("rows: %d, labels used by picker: %d" % (n, used))
    print("goals:", [c.name for c in tbl.cols.y])
    print("picker chose row %d: goals %s, distance to heaven %s" % (
        pick, [pick_row[c.at] for c in tbl.cols.y], rounded(Y(pick_row), 3)))
    print("true best row %d: goals %s, distance to heaven %s" % (
        index[id(best_row)], [best_row[c.at] for c in tbl.cols.y],
        rounded(best_score, 3)))
    med = lambda t: sorted(t)[len(t) // 2]
    print("median distance to heaven over %d repeats (lower is better):" % trials)
    print("  picker %s  random %s  best %s" % (
        rounded(med(picker_scores), 3), rounded(med(random_scores), 3),
        rounded(best_score, 3)))
    print("ranks (0 best; ties share a rank):", rk)
    out = {"ranks": {"picker": rk["picker"], "random": rk["random"],
                     "best": rk["best"]}, "pick": pick}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
