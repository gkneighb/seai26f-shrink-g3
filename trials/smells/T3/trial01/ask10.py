import csv
import json
import random
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return 0.0


def percentile_ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    n = max(len(values) - 1, 1)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        r = (i + j) / 2 / n
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def main(argv):
    path = argv[1]
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+") and h[:1].isupper()]
    n = len(rows)

    if len(argv) > 2:
        cand = [int(a) for a in argv[2:] if a.strip().lstrip("-").isdigit() and 0 <= int(a) < n]
    else:
        cand = list(range(n))
    if not cand:
        cand = list(range(n))

    def score(r):
        return sum(num(rows[r][idx[g]]) for g in goals)

    # Heuristic from non-goal features only (no goal lookups)
    feats = ["LOC_method", "CYCLO_method", "ATFD_method", "MAXNESTING_method",
             "NOLV_method", "FDP_method", "CINT_method", "CFNAMM_method"]
    feats = [f for f in feats if f in idx]
    heur = [0.0] * len(cand)
    for f in feats:
        vals = [num(rows[r][idx[f]]) for r in cand]
        pr = percentile_ranks(vals)
        heur = [h + p for h, p in zip(heur, pr)]
    order = sorted(range(len(cand)), key=lambda i: -heur[i])
    shortlist = [cand[i] for i in order[:12]]

    # Look at goals of at most 12 rows, pick the best of them
    pick = shortlist[0]
    best_seen = score(pick)
    for r in shortlist[1:]:
        s = score(r)
        if s > best_seen:
            best_seen, pick = s, r

    rng = random.Random(0)
    rand_rows = rng.sample(cand, min(12, len(cand)))
    rand_score = max(score(r) for r in rand_rows)

    best_row = max(cand, key=score)
    best_score = score(best_row)

    picker_score = score(pick)
    distinct = sorted({picker_score, rand_score, best_score}, reverse=True)
    rank = {v: i for i, v in enumerate(distinct)}

    print("Goals summed: " + " + ".join(goals))
    print(f"Rows considered: {len(cand)}")
    print(f"Picker chose row {pick} (score {picker_score}) after inspecting {len(shortlist)} rows")
    print(f"12 random rows {sorted(rand_rows)}: best score {rand_score}")
    print(f"Best row in the data: row {best_row} (score {best_score})")
    out = {
        "ranks": {
            "picker": rank[picker_score],
            "random": rank[rand_score],
            "best": rank[best_score],
        },
        "pick": pick,
    }
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv)
