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
        return None


def pct_ranks(values):
    """Percentile rank per value (None -> 0.5)."""
    idx = [i for i, v in enumerate(values) if v is not None]
    idx.sort(key=lambda i: values[i])
    out = [0.5] * len(values)
    n = len(idx)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[idx[j + 1]] == values[idx[i]]:
            j += 1
        p = ((i + j) / 2) / max(n - 1, 1)
        for k in range(i, j + 1):
            out[idx[k]] = p
        i = j + 1
    return out


def heuristic(header, rows, spec):
    col = {h: i for i, h in enumerate(header)}
    total = [0.0] * len(rows)
    for name, sign in spec:
        if name not in col:
            continue
        vals = [num(r[col[name]]) if col[name] < len(r) else None for r in rows]
        pr = pct_ranks(vals)
        for i, p in enumerate(pr):
            total[i] += sign * p
    return total


def goal_score(header, row):
    s = 0.0
    for name in ("Is_LM+", "Is_FE+"):
        if name in header:
            k = header.index(name)
            v = num(row[k]) if k < len(row) else None
            s += v if v is not None else 0.0
    return s


def main():
    path = sys.argv[1]
    extra = [int(x) for x in sys.argv[2:] if x.lstrip("-").isdigit()]
    header, rows = load(path)
    n = len(rows)
    scores = [goal_score(header, r) for r in rows]

    lm = heuristic(header, rows, [("LOC_method", 1), ("CYCLO_method", 1),
                                  ("MAXNESTING_method", 1), ("NOLV_method", 1),
                                  ("CC_method", 1)])
    fe = heuristic(header, rows, [("ATFD_method", 1), ("FDP_method", -1),
                                  ("LAA_method", -1), ("CFNAMM_method", 1),
                                  ("CINT_method", 0.5)])
    order_lm = sorted(range(n), key=lambda i: -lm[i])
    order_fe = sorted(range(n), key=lambda i: -fe[i])
    cands = []
    for a, b in zip(order_lm, order_fe):
        for c in (a, b):
            if c not in cands and len(cands) < 12:
                cands.append(c)
        if len(cands) >= 12:
            break
    # picker looks at goals of these (at most 12) rows
    pick = max(cands, key=lambda i: (scores[i], -cands.index(i)))
    picker_score = scores[pick]

    rng = random.Random(0)
    rand_rows = rng.sample(range(n), min(12, n))
    rand_best = max(rand_rows, key=lambda i: scores[i])
    random_score = scores[rand_best]

    best = max(range(n), key=lambda i: scores[i])
    best_score = scores[best]

    levels = sorted({picker_score, random_score, best_score}, reverse=True)
    rank = {s: i for i, s in enumerate(levels)}
    ranks = {"picker": rank[picker_score], "random": rank[random_score],
             "best": rank[best_score]}

    print(f"Rows in codebase: {n}")
    print("Score = Is_LM+ + Is_FE+ (0 to 2, higher is better)")
    print(f"Base rate of smelly methods (score>=1): "
          f"{sum(1 for s in scores if s >= 1) / max(n, 1):.3f}")
    print(f"Picker: 12 rows chosen by size/complexity/envy heuristics, "
          f"best of them is row {pick} with score {picker_score}")
    print(f"Random 12: best is row {rand_best} with score {random_score}")
    print(f"Best in codebase: row {best} with score {best_score}")
    print(f"Smelly methods among picker's 12: "
          f"{sum(1 for c in cands if scores[c] >= 1)}; "
          f"among random 12: {sum(1 for c in rand_rows if scores[c] >= 1)}")
    for r in extra:
        if 0 <= r < n:
            print(f"Row {r}: score {scores[r]}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
