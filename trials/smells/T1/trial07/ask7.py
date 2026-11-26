import csv
import json
import sys

POS = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
       "ATFD_method", "CINT_method", "CFNAMM_method", "FANOUT_method",
       "CC_method", "CM_method"]
NEG = ["LAA_method"]
GOALS = {"Is_LM+", "Is_FE+"}


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        return [{k: v for k, v in row.items() if k not in GOALS} for row in r]


def zscores(rows, col):
    vals = [num(r.get(col)) for r in rows]
    present = [v for v in vals if v is not None]
    if len(present) < 2:
        return [0.0] * len(rows)
    m = sum(present) / len(present)
    sd = (sum((v - m) ** 2 for v in present) / len(present)) ** 0.5
    if sd == 0:
        return [0.0] * len(rows)
    return [0.0 if v is None else max(min((v - m) / sd, 6), -6) for v in vals]


def score_rows(rows):
    total = [0.0] * len(rows)
    for c in POS:
        if rows and c in rows[0]:
            for i, z in enumerate(zscores(rows, c)):
                total[i] += z
    for c in NEG:
        if rows and c in rows[0]:
            for i, z in enumerate(zscores(rows, c)):
                total[i] -= z
    return total


def main():
    rows = load(sys.argv[1])
    sc = score_rows(rows)
    order = sorted(range(len(rows)), key=lambda i: -sc[i])
    picks = order[:12]
    print("Review these 12 methods (row numbers, most suspicious first), ranked by an "
          "unsupervised heuristic combining size, complexity, nesting, foreign-data access "
          "and coupling (no goal labels were inspected):")
    for i in picks:
        print(f"  row {i}: score {sc[i]:.2f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
