import csv
import json
import random
import sys

PROXY = ["ATFD_method", "FDP_method", "LOC_method", "CYCLO_method",
         "MAXNESTING_method", "CFNAMM_method", "NOLV_method"]
GOALS = ["Is_LM+", "Is_FE+"]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def goal_score(row):
    return sum((num(row.get(g)) or 0.0) for g in GOALS)


def proxy_scores(rows):
    # percentile-rank each proxy column, then sum; uses no goal columns
    total = [0.0] * len(rows)
    for col in PROXY:
        vals = [(num(r.get(col)), i) for i, r in enumerate(rows)]
        vals = [(v, i) for v, i in vals if v is not None]
        vals.sort()
        n = len(vals)
        k = 0
        while k < n:
            j = k
            while j + 1 < n and vals[j + 1][0] == vals[k][0]:
                j += 1
            pct = ((k + j) / 2) / max(n - 1, 1)
            for m in range(k, j + 1):
                total[vals[m][1]] += pct
            k = j + 1
    return total


def rank_of(score, all_scores):
    distinct = sorted(set(all_scores), reverse=True)
    return distinct.index(score)


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    rows = load(sys.argv[1])
    n = len(rows)
    if n == 0:
        print("no data")
        print('RESULT {"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}')
        return
    rng = random.Random(1)

    given = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    given = [g for g in given if 0 <= g < n]
    if given:
        cand = given[:12]
    else:
        ps = proxy_scores(rows)
        cand = sorted(range(n), key=lambda i: -ps[i])[:12]

    pick = max(cand, key=lambda i: (goal_score(rows[i]), -i))
    pick_score = goal_score(rows[pick])

    rand_rows = rng.sample(range(n), min(12, n))
    rand_best = max(rand_rows, key=lambda i: goal_score(rows[i]))
    rand_score = goal_score(rows[rand_best])

    scores = [goal_score(r) for r in rows]
    best = max(range(n), key=lambda i: scores[i])
    best_score = scores[best]

    three = [pick_score, rand_score, best_score]
    ranks = {
        "picker": rank_of(pick_score, three),
        "random": rank_of(rand_score, three),
        "best": rank_of(best_score, three),
    }

    print(f"Rows in file: {n}")
    print(f"Goal score = Is_LM+ + Is_FE+ (max 2).")
    print(f"Picker (looked at goals of {len(cand)} rows, chose row {pick}): score {pick_score}")
    print(f"Random 12 rows (best of them, row {rand_best}): score {rand_score}")
    print(f"Best row in whole codebase (row {best}): score {best_score}")
    print(f"Rows with the max score: {sum(1 for s in scores if s == best_score)}")
    print(f"Mean score over all rows: {sum(scores)/n:.3f}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
