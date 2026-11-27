import sys
import csv
import json
import random

import numpy as np

HEUR_POS = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
            "ATFD_method", "FDP_method", "FANOUT_method", "CINT_method",
            "CFNAMM_method"]
HEUR_NEG = ["LAA_method"]


def num(s):
    s = s.strip()
    if s == "?" or s == "":
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def goal_score(header, rows):
    """Combined goal value per row: sum of maximised goals minus minimised ones."""
    sc = np.zeros(len(rows))
    for j, h in enumerate(header):
        if h[-1:] in "+-" and h[:1].isupper():
            sign = 1.0 if h.endswith("+") else -1.0
            for i, row in enumerate(rows):
                v = num(row[j])
                if v == v:
                    sc[i] += sign * v
    return sc


def heuristic(header, rows):
    """Goal-free prior: long, complex, envious-looking methods score high."""
    n = len(rows)
    total = np.zeros(n)
    for names, sign in ((HEUR_POS, 1.0), (HEUR_NEG, -1.0)):
        for nm in names:
            if nm not in header:
                continue
            j = header.index(nm)
            col = np.array([num(r[j]) for r in rows])
            if np.all(np.isnan(col)):
                continue
            col = np.where(np.isnan(col), np.nanmedian(col), col)
            sd = col.std()
            if sd > 0:
                total += sign * (col - col.mean()) / sd
    return total


def rank_of(value, values):
    return len({v for v in values if v > value})


def main():
    path = sys.argv[1]
    header, rows = load(path)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        cand = [int(x) for x in sys.argv[2:] if 0 <= int(x) < len(rows)]
    if not cand:
        print("no rows")
        return
    score = goal_score(header, rows)
    heur = heuristic(header, rows)

    # picker: look at goals only for the 12 top-ranked rows by the prior
    order = sorted(cand, key=lambda i: -heur[i])[:12]
    pick = max(order, key=lambda i: (score[i], heur[i]))

    # random: 12 random rows, best of them
    rng = random.Random(0)
    rand_rows = rng.sample(cand, min(12, len(cand)))
    rand_best = max(rand_rows, key=lambda i: score[i])

    best = max(cand, key=lambda i: score[i])

    vals = {"picker": score[pick], "random": score[rand_best], "best": score[best]}
    allv = list(vals.values())
    ranks = {k: rank_of(v, allv) for k, v in vals.items()}

    print("Rows considered:", len(cand))
    print("Picker examined 12 rows, chose row %d (goal sum %.0f)" % (pick, vals["picker"]))
    print("12 random rows: best goal sum %.0f (row %d)" % (vals["random"], rand_best))
    print("Best row in whole data: row %d (goal sum %.0f)" % (best, vals["best"]))
    print("Smelly methods among picker's 12: %d; among random 12: %d" % (
        sum(1 for i in order if score[i] > 0),
        sum(1 for i in rand_rows if score[i] > 0)))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": int(pick)}))


if __name__ == "__main__":
    main()
