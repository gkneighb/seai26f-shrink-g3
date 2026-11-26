import sys
import json

import numpy as np

from ask1 import load, to_num

POS = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
       "ATFD_method", "FDP_method", "CINT_method", "CFNAMM_method",
       "CC_method", "FANOUT_method"]
NEG = ["LAA_method"]


def column(header, rows, name):
    i = header.index(name)
    v = [to_num(r[i]) if i < len(r) else None for r in rows]
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def pct_rank(x):
    n = len(x)
    out = np.zeros(n)
    ok = ~np.isnan(x)
    if ok.sum() == 0:
        return out
    vals = x[ok]
    order = vals.argsort(kind="mergesort")
    ranks = np.empty(len(vals))
    # average ranks for ties
    sv = vals[order]
    r = np.arange(len(vals), dtype=float)
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2.0
        i = j + 1
    ranks[order] = r
    out[ok] = ranks / max(1, len(vals) - 1)
    out[~ok] = 0.5
    return out


def rank_rows(header, rows):
    score = np.zeros(len(rows))
    used = []
    for c in POS:
        if c in header:
            score += pct_rank(column(header, rows, c))
            used.append(c)
    for c in NEG:
        if c in header:
            score += 1 - pct_rank(column(header, rows, c))
            used.append(c)
    return score, used


def main():
    path = sys.argv[1]
    header, rows = load(path)
    score, used = rank_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -score[i])
    picks = order[:12]
    print("Recommended 12 methods for deep review (best first), ranked by size, "
          "complexity and foreign-data-access metrics (no goal values were read):")
    for i in picks:
        print("row %d: risk score %.2f" % (i, score[i]))
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
