import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return 0.0


def pct_rank(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    n = max(len(vals) - 1, 1)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2 / n
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def heuristic(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    pos = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
           "ATFD_method", "CINT_method", "FANOUT_method", "CFNAMM_method",
           "CDISP_method", "NOAV_method"]
    neg = ["LAA_method"]
    score = [0.0] * len(rows)
    for c in pos:
        if c in idx:
            rk = pct_rank([num(r[idx[c]]) for r in rows])
            for i, v in enumerate(rk):
                score[i] += v
    for c in neg:
        if c in idx:
            rk = pct_rank([num(r[idx[c]]) for r in rows])
            for i, v in enumerate(rk):
                score[i] += 1 - v
    return score


def main():
    header, rows = load(sys.argv[1])
    idx = {h: i for i, h in enumerate(header)}
    score = heuristic(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -score[i])
    cand = order[:12]
    lm, fe = idx["Is_LM+"], idx["Is_FE+"]
    gains = {}
    for i in cand:
        gains[i] = num(rows[i][lm]) + num(rows[i][fe])
    picks = sorted(cand, key=lambda i: (-gains[i], -score[i]))
    print("Twelve methods to deep-review (best first), ranked by size/complexity/foreign-data-access heuristic:")
    for i in picks:
        print(f"row {i}: heuristic={score[i]:.2f} LM+={rows[i][lm]} FE+={rows[i][fe]}")
    print("RESULT " + json.dumps({"labelled": sorted(cand), "picks": picks}))


if __name__ == "__main__":
    main()
