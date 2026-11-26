import sys
import csv
import json
import random


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(v):
    try:
        v = v.strip()
        if v == "?" or v == "":
            return None
        return float(v)
    except Exception:
        return None


def zscores(vals):
    ok = [v for v in vals if v is not None]
    if not ok:
        return [0.0] * len(vals)
    m = sum(ok) / len(ok)
    sd = (sum((v - m) ** 2 for v in ok) / len(ok)) ** 0.5 or 1.0
    return [0.0 if v is None else (v - m) / sd for v in vals]


def rank_of(value, all_values):
    return sorted(set(all_values), reverse=True).index(value)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            try:
                i = int(a.strip(","))
                if 0 <= i < len(rows):
                    sel.append(i)
            except ValueError:
                pass
        if sel:
            cand = sorted(set(sel))

    goals = [i for i, h in enumerate(header)
             if h and h[0].isupper() and h[-1] in "+-" and not h.endswith("X")]
    sign = {i: (1 if header[i][-1] == "+" else -1) for i in goals}

    def score(r):
        s = 0.0
        for g in goals:
            v = num(rows[r][g]) if g < len(rows[r]) else None
            s += sign[g] * (v if v is not None else 0.0)
        return s

    # heuristic: long, complex, data-hungry, low locality methods
    weights = {"LOC_method": 1, "CYCLO_method": 1, "ATFD_method": 1.5,
               "MAXNESTING_method": 0.5, "NOLV_method": 0.5,
               "LAA_method": -1, "FDP_method": 0.3, "CINT_method": 0.3,
               "FANOUT_method": 0.3, "CFNAMM_method": 0.3}
    h = {n: i for i, n in enumerate(header)}
    heur = {r: 0.0 for r in cand}
    for name, w in weights.items():
        if name in h:
            col = h[name]
            vals = [num(rows[r][col]) if col < len(rows[r]) else None for r in cand]
            for r, z in zip(cand, zscores(vals)):
                heur[r] += w * z

    order = sorted(cand, key=lambda r: -heur[r])
    looked = order[:12]
    pick = max(looked, key=lambda r: (score(r), heur[r]))

    rng = random.Random(1)
    rand12 = rng.sample(cand, min(12, len(cand)))
    rand_best = max(score(r) for r in rand12)
    rand_mean = sum(score(r) for r in rand12) / len(rand12)

    all_scores = [score(r) for r in cand]
    best_row = max(cand, key=score)
    best = score(best_row)
    ps = score(pick)

    pool = all_scores + [ps, rand_best, best]
    ranks = {"picker": rank_of(ps, pool),
             "random": rank_of(rand_best, pool),
             "best": rank_of(best, pool)}

    print("Goal score = sum of Is_LM+ and Is_FE+ (max 2).")
    print(f"Rows considered: {len(cand)}")
    print(f"Picker: looked at {len(looked)} rows, chose row {pick} (score {ps:g}); "
          f"{sum(score(r) > 0 for r in looked)} of 12 inspected were smelly.")
    print(f"Random 12: best score {rand_best:g}, mean score {rand_mean:g}, "
          f"{sum(score(r) > 0 for r in rand12)} smelly.")
    print(f"Best in codebase: row {best_row} (score {best:g}).")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
