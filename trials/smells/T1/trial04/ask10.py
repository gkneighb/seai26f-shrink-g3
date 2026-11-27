import csv
import json
import random
import sys


def num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    low = v.lower()
    if low == "true":
        return 1.0
    if low == "false":
        return 0.0
    try:
        return float(v)
    except ValueError:
        return None


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def heuristic_scores(header, rows, idxs):
    # Unsupervised guess at smelliness: big, complex, uses foreign data, little local access.
    plus = ["ATFD_method", "LOC_method", "CYCLO_method", "MAXNESTING_method",
            "NOLV_method", "FANOUT_method", "FDP_method", "CINT_method", "CFNAMM_method"]
    minus = ["LAA_method"]
    cols = {}
    for name in plus + minus:
        if name in header:
            cols[name] = header.index(name)
    stats = {}
    for name, c in cols.items():
        vals = [num(rows[i][c]) for i in idxs if c < len(rows[i])]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
        stats[name] = (m, sd)
    sc = {}
    for i in idxs:
        s = 0.0
        for name, (m, sd) in stats.items():
            c = cols[name]
            v = num(rows[i][c]) if c < len(rows[i]) else None
            if v is None:
                continue
            z = (v - m) / sd
            s += -z if name in minus else z
        sc[i] = s
    return sc


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal_cols = [i for i, h in enumerate(header) if h.endswith("+")]

    def goal(i):
        tot = 0.0
        for c in goal_cols:
            v = num(rows[i][c]) if c < len(rows[i]) else None
            if v is None:
                return None
            tot += v
        return tot

    if len(sys.argv) > 2:
        pool = [int(a) for a in sys.argv[2:] if a.strip().lstrip("-").isdigit()]
        pool = [i for i in pool if 0 <= i < len(rows)]
    else:
        pool = list(range(len(rows)))
    pool = [i for i in pool if goal(i) is not None]
    if not pool:
        print("No usable rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return

    k = min(12, len(pool))
    hs = heuristic_scores(header, rows, pool)
    looked = sorted(pool, key=lambda i: (-hs[i], i))[:k]
    pick = max(looked, key=lambda i: (goal(i), -looked.index(i)))

    rng = random.Random(0)
    rand = rng.sample(pool, k)
    rand_best = max(rand, key=lambda i: (goal(i), -rand.index(i)))

    best_row = max(pool, key=lambda i: (goal(i), -i))
    values = sorted({goal(i) for i in pool}, reverse=True)

    def rank(v):
        return values.index(v)

    rp, rr, rb = rank(goal(pick)), rank(goal(rand_best)), rank(goal(best_row))

    n_all = len(pool)
    mean = sum(goal(i) for i in pool) / n_all
    print(f"Goals summed per method: {', '.join(header[c] for c in goal_cols)} (max {2 * len(goal_cols) // 2 * 1 if False else len(goal_cols)})")
    print(f"Methods considered: {n_all}; average goal score: {mean:.3f}")
    print(f"Picker looked at {k} methods chosen by a size/complexity/foreign-data heuristic.")
    print(f"  picked row {pick}, score {goal(pick):.0f}; smelly among the {k}: "
          f"{sum(1 for i in looked if goal(i) > 0)}")
    print(f"Random {k} methods: best score {goal(rand_best):.0f} (row {rand_best}); smelly among them: "
          f"{sum(1 for i in rand if goal(i) > 0)}")
    print(f"Best in codebase: row {best_row}, score {goal(best_row):.0f}")
    print(f"Ranks (0 is best): picker {rp}, random {rr}, best {rb}")
    print("RESULT " + json.dumps({"ranks": {"picker": rp, "random": rr, "best": rb}, "pick": pick}))


if __name__ == "__main__":
    main()
