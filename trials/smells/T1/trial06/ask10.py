import csv
import json
import random
import sys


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


def goal_cols(header):
    return [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]


def goal_value(row, header, gcols):
    total = 0.0
    for i in gcols:
        v = num(row[i]) if i < len(row) else None
        if v is None:
            v = 0.0
        total += v if header[i].endswith("+") else -v
    return total


def heuristic(header, rows, cand):
    # Unsupervised prior: long/complex/nested methods (Long Method) and
    # methods accessing foreign data a lot, with little local access (Feature Envy).
    pos = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
           "ATFD_method", "FDP_method", "CFNAMM_method", "CINT_method", "FANOUT_method"]
    neg = ["LAA_method"]
    idx = {h: i for i, h in enumerate(header)}
    mx = {}
    for name in pos + neg:
        if name in idx:
            vals = [num(rows[k][idx[name]]) for k in cand]
            vals = [v for v in vals if v is not None]
            mx[name] = max(vals) if vals and max(vals) > 0 else 1.0
    scores = {}
    for k in cand:
        s = 0.0
        for name in pos:
            if name in idx:
                v = num(rows[k][idx[name]])
                if v is not None:
                    s += v / mx[name]
        for name in neg:
            if name in idx:
                v = num(rows[k][idx[name]])
                if v is not None:
                    s -= v / mx[name]
        scores[k] = s
    return scores


def dense_ranks(vals):
    distinct = sorted(set(vals.values()), reverse=True)
    return {k: distinct.index(v) for k, v in vals.items()}


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gcols = goal_cols(header)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        sel = [k for k in sel if 0 <= k < len(rows)]
        if sel:
            cand = sel
    if not cand:
        print("no rows")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return

    gv = {k: goal_value(rows[k], header, gcols) for k in cand}

    # picker: look at goals of at most 12 rows, chosen by heuristic
    hs = heuristic(header, rows, cand)
    look = sorted(cand, key=lambda k: -hs[k])[:12]
    pick = max(look, key=lambda k: (gv[k], hs[k]))
    picker_val = gv[pick]

    rng = random.Random(1)
    rsample = rng.sample(cand, min(12, len(cand)))
    rand_pick = max(rsample, key=lambda k: gv[k])
    random_val = gv[rand_pick]

    best = max(cand, key=lambda k: gv[k])
    best_val = gv[best]

    ranks = dense_ranks({"picker": picker_val, "random": random_val, "best": best_val})

    print("Goals: %s (summed; higher is better)" % ", ".join(header[i] for i in gcols))
    print("Rows considered: %d" % len(cand))
    print("Picker: examined 12 rows, chose row %d, goal score %g" % (pick, picker_val))
    print("Random 12 (best of them): row %d, goal score %g" % (rand_pick, random_val))
    print("True best in codebase: row %d, goal score %g" % (best, best_val))
    print("Rank (0 = best): picker %d, random %d, best %d"
          % (ranks["picker"], ranks["random"], ranks["best"]))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
