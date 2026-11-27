import csv
import json
import sys

import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def to_float(v):
    try:
        return float(v)
    except ValueError:
        return float("nan")


def rank_norm(col):
    col = np.array(col, dtype=float)
    med = np.nanmedian(col) if not np.all(np.isnan(col)) else 0.0
    col = np.where(np.isnan(col), med, col)
    order = col.argsort(kind="stable")
    ranks = np.empty(len(col))
    ranks[order] = np.arange(len(col))
    return ranks / max(len(col) - 1, 1)


def heuristic(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    pos = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
           "ATFD_method", "CINT_method", "FANOUT_method", "CFNAMM_method",
           "CC_method", "CM_method", "NOP_method"]
    neg = ["LAA_method"]
    n = len(rows)
    score = np.zeros(n)
    for name in pos:
        if name in idx:
            score += rank_norm([to_float(r[idx[name]]) for r in rows])
    for name in neg:
        if name in idx:
            score -= 0.5 * rank_norm([to_float(r[idx[name]]) for r in rows])
    return score


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi = [header.index("Is_LM+"), header.index("Is_FE+")]
    score = heuristic(header, rows)
    order = list(np.argsort(-score, kind="stable"))
    k = min(12, len(rows))
    labelled = [int(i) for i in order[:k]]
    actual = {}
    for i in labelled:
        g = sum(to_float(rows[i][c]) for c in gi)
        actual[i] = 0.0 if np.isnan(g) else g
    picks = sorted(labelled, key=lambda i: (-actual[i], -score[i]))
    print("Review these methods (row numbers, best first):")
    for i in picks:
        print(f"row {i}: heuristic score {score[i]:.2f}, smell flags sum {actual[i]:.0f}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
