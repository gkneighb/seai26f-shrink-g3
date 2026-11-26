import csv
import sys
import random
import json


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def pct_ranks(vals):
    # percentile rank per row; missing -> 0.5
    idx = [(v, i) for i, v in enumerate(vals) if v is not None]
    idx.sort()
    out = [0.5] * len(vals)
    n = max(len(idx) - 1, 1)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1][0] == idx[i][0]:
            j += 1
        p = ((i + j) / 2) / n
        for k in range(i, j + 1):
            out[idx[k][1]] = p
        i = j + 1
    return out


def dense_rank(values):
    distinct = sorted(set(values), reverse=True)
    return [distinct.index(v) for v in values]


def main():
    path = sys.argv[1]
    header, rows = load(path)
    cand = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else list(range(len(rows)))
    cand = [c for c in cand if 0 <= c < len(rows)]
    col = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]

    def gval(r):
        s = 0.0
        for g in goals:
            v = num(rows[r][col[g]])
            s += v if v is not None else 0.0
        return s

    # heuristic score from non-goal features (no goal peeking)
    pos = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "ATFD_method", "FDP_method",
           "CFNAMM_method", "CINT_method", "FANOUT_method"]
    neg = ["LAA_method"]
    score = [0.0] * len(cand)
    for name, sign in [(p, 1) for p in pos if p in col] + [(n, -1) for n in neg if n in col]:
        vals = [num(rows[c][col[name]]) for c in cand]
        pr = pct_ranks(vals)
        for k in range(len(cand)):
            score[k] += sign * pr[k]
    order = sorted(range(len(cand)), key=lambda k: -score[k])
    shortlist = [cand[k] for k in order[:12]]
    pick = max(shortlist, key=gval)  # looks at goals of 12 rows only

    rng = random.Random(1)
    rand12 = rng.sample(cand, min(12, len(cand)))
    rand_best = max(gval(r) for r in rand12)
    rand_mean = sum(gval(r) for r in rand12) / len(rand12)
    best_row = max(cand, key=gval)
    best_v = gval(best_row)
    pick_v = gval(pick)

    ranks = dense_rank([pick_v, rand_best, best_v])
    print("Goals (summed, max %d): %s" % (len(goals), ", ".join(goals)))
    print("Rows considered: %d" % len(cand))
    print("Picker's 12 rows (by smell-like metrics): %s" % shortlist)
    print("Picker's chosen row %d: goal sum %.0f" % (pick, pick_v))
    print("Random 12 rows: best goal sum %.0f, mean %.2f" % (rand_best, rand_mean))
    print("True best row %d: goal sum %.0f" % (best_row, best_v))
    print("Ranks (0 best): picker %d, random %d, best %d" % tuple(ranks))
    print("RESULT " + json.dumps({"ranks": {"picker": ranks[0], "random": ranks[1], "best": ranks[2]},
                                  "pick": pick}))


if __name__ == "__main__":
    main()
