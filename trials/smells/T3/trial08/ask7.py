import sys, csv, json
import numpy as np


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
        return np.nan


def zcol(X, j):
    c = X[:, j].copy()
    if np.all(np.isnan(c)):
        return np.zeros(len(c))
    c[np.isnan(c)] = np.nanmedian(c)
    s = c.std()
    return (c - np.nanmean(c)) / s if s > 0 else np.zeros(len(c))


def heuristic(header, rows):
    X = np.array([[num(v) for v in r] for r in rows])
    idx = {h: i for i, h in enumerate(header)}
    pos = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
           "ATFD_method", "CFNAMM_method", "FANOUT_method", "CINT_method"]
    neg = ["LAA_method"]
    s = np.zeros(len(rows))
    for p in pos:
        if p in idx:
            s += zcol(X, idx[p])
    for p in neg:
        if p in idx:
            s -= 0.5 * zcol(X, idx[p])
    return s


def main():
    header, rows = load(sys.argv[1])
    idx = {h: i for i, h in enumerate(header)}
    score = heuristic(header, rows)
    order = list(np.argsort(-score))
    cand = [int(i) for i in order[:12]]
    gi = [idx["Is_LM+"], idx["Is_FE+"]]
    vals = {}
    for i in cand:
        g = [num(rows[i][j]) for j in gi]
        vals[i] = float(np.nansum(g))
    picks = sorted(cand, key=lambda i: (-vals[i], -score[i]))
    print("Twelve methods to deep-review (best first), ranked by smell labels checked and size/coupling heuristic:")
    for i in picks:
        print(f"row {i}: smells found={vals[i]:.0f}, heuristic={score[i]:.2f}")
    print("RESULT " + json.dumps({"labelled": cand, "picks": picks}))


if __name__ == "__main__":
    main()
