import sys, json
from math import sqrt
from ezr import Tbl, csv, srand, some


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def main(path, picks=None):
    tbl = Tbl(csv(path))
    goal = tbl.cols.y[0]
    allrows = tbl.rows
    index = {id(r): i for i, r in enumerate(allrows)}
    tbl.rows = [r for r in allrows if num(r[goal.at])]
    rows = tbl.rows
    srand(1234567891)
    lab = tbl.acquirer(12)
    lab = lab[:12]
    pick_row = min(lab, key=lambda r: r[goal.at])
    pick = index[id(pick_row)]
    rnd = some(rows, 12)
    rnd_best = min(rnd, key=lambda r: r[goal.at])
    best_row = min(rows, key=lambda r: r[goal.at])
    ys = [r[goal.at] for r in rows]
    mu = sum(ys) / len(ys)
    sd = sqrt(sum((y - mu) ** 2 for y in ys) / max(1, len(ys) - 1)) or 1.0
    vals = {"picker": pick_row[goal.at], "random": rnd_best[goal.at],
            "best": best_row[goal.at]}
    order = sorted(vals, key=lambda k: vals[k])
    ranks = {}
    rank, lead = -1, None
    for k in order:
        if lead is None or vals[k] - vals[lead] > 0.35 * sd:
            rank += 1
            lead = k
        ranks[k] = rank
    print("Cheapest bill found (%s, lower is better):" % goal.name)
    print("  picker (12 labels): row %d, bill %s" % (pick, vals["picker"]))
    print("  12 random configs : best bill %s (row %d)"
          % (vals["random"], index[id(rnd_best)]))
    print("  cheapest ever seen: row %d, bill %s"
          % (index[id(best_row)], vals["best"]))
    print("Ranks (0 best, ties shared; tie if gap <= 0.35 sd = %.4g): %s"
          % (0.35 * sd, ranks))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
