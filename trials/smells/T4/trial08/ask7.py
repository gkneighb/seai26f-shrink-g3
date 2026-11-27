import sys
import json

import numpy as np

from ask1 import load
from ask2 import build


def rank01(col):
    col = np.asarray(col, float)
    order = col.argsort(kind="mergesort")
    r = np.empty(len(col))
    r[order] = np.arange(len(col))
    # average ties by value
    for v in np.unique(col):
        m = col == v
        r[m] = r[m].mean()
    return r / max(1, len(col) - 1)


def pick(path, k=12):
    header, rows = load(path)
    goals, feats, X, get = build(header, rows)
    X = np.asarray(X, float)
    n = len(rows)
    fi = {f: j for j, f in enumerate(feats)}

    def grp(names, invert=()):
        parts = []
        for h in names:
            if h in fi:
                r = rank01(X[:, fi[h]])
                parts.append(1 - r if h in invert else r)
        return np.mean(parts, axis=0) if parts else np.zeros(n)

    lm = grp(["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method", "CC_method"])
    fe = grp(["ATFD_method", "FDP_method", "CFNAMM_method", "CINT_method", "LAA_method"],
             invert=("LAA_method",))
    score = np.maximum(lm, fe) + 0.5 * (lm + fe) / 2
    order = sorted(range(n), key=lambda i: -score[i])
    return order[:k], score, rows, get


def main():
    picks, score, rows, get = pick(sys.argv[1])
    print("Twelve methods to deep-review first (row numbers, 0-based), worst first.")
    print("Ranked from size/complexity (long method) and foreign-data-access (feature envy) metrics;")
    print("no goal labels were inspected.")
    for i in picks:
        print(f"row {i}: score={score[i]:.2f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
