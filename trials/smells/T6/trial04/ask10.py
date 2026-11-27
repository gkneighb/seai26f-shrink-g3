import sys, json
from ezr import Tbl, csv, srand, some
from ask7 import pct, column


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def dist(t, row):
    """Distance to heaven on raw goals (0 = smelliest); unlabelled rows count as worst."""
    ys = [row[c.at] for c in t.cols.y]
    if not all(num(v) for v in ys):
        return 1.0
    return (sum((1 - v) ** 2 for v in ys) / max(1, len(ys))) ** 0.5


def picker_rows(t, k=12):
    n = len(t.rows)
    lm_cols = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method"]
    fe_cols = [("ATFD_method", 1), ("FDP_method", 1), ("CFNAMM_method", 1),
               ("LAA_method", -1)]
    lm = [0.0] * n
    for name in lm_cols:
        for i, p in enumerate(pct(column(t, name))):
            lm[i] += p / len(lm_cols)
    fe = [0.0] * n
    for name, s in fe_cols:
        for i, p in enumerate(pct(column(t, name), s)):
            fe[i] += p / len(fe_cols)
    score = [max(lm[i], fe[i]) + 0.01 * (lm[i] + fe[i]) for i in range(n)]
    return sorted(range(n), key=lambda i: (-score[i], i))[:k]


def main(file):
    t = Tbl(csv(file))
    n = len(t.rows)
    d = [dist(t, r) for r in t.rows]
    cand = picker_rows(t, 12)
    pick = min(cand, key=lambda i: (d[i], i))
    srand(1234567891)
    rnd = some(list(range(n)), 12)
    rpick = min(rnd, key=lambda i: (d[i], i))
    lab = [i for i in range(n) if d[i] < 1.0 or
           all(num(t.rows[i][c.at]) for c in t.cols.y)]
    best = min(lab or range(n), key=lambda i: (d[i], i))
    vals = {"picker": d[pick], "random": d[rpick], "best": d[best]}
    order = sorted(vals, key=lambda k: vals[k])
    ranks, r, prev = {}, -1, None
    for k in order:
        if prev is None or abs(vals[k] - prev) > 1e-9:
            r += 1
            prev = vals[k]
        ranks[k] = r
    print("Picker (12 candidates from code metrics, goals of those 12 inspected): "
          "chose row %d, distance to smelly %.3f" % (pick, d[pick]))
    print("Random 12: best row %d, distance to smelly %.3f" % (rpick, d[rpick]))
    print("True best in codebase: row %d, distance to smelly %.3f" % (best, d[best]))
    print("Ranks (0 = best, ties share): %s" % ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1])
