import sys
import json

from ask1 import load, num


def rank_pct(vals):
    import numpy as np
    v = np.asarray(vals, dtype=float)
    order = v.argsort(kind="mergesort")
    r = np.empty(len(v))
    # average ranks for ties
    sv = v[order]
    i = 0
    n = len(v)
    while i < n:
        j = i
        while j + 1 < n and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r / max(1, n - 1)


def pick(header, rows, k=12):
    idx = {h: i for i, h in enumerate(header)}

    def col(name):
        i = idx.get(name)
        if i is None:
            return None
        return rank_pct([(num(r[i]) if i < len(r) else None) or 0.0 for r in rows])

    lm_cols = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method", "CM_method"]
    fe_cols = ["ATFD_method", "FDP_method", "CFNAMM_method", "FANOUT_method", "CINT_method"]
    n = len(rows)

    def avg(names, w=None):
        cs = [col(c) for c in names]
        cs = [c for c in cs if c is not None]
        if not cs:
            return [0.0] * n
        return sum(cs) / len(cs)

    lm = avg(lm_cols)
    fe = avg(fe_cols)
    laa = col("LAA_method")
    if laa is not None:
        fe = fe + 0.5 * (1 - laa) / 5.0
    loc = col("LOC_method")
    score = [max(lm[i], fe[i]) + 0.5 * min(lm[i], fe[i]) + (0.2 * loc[i] if loc is not None else 0)
             for i in range(n)]
    order = sorted(range(n), key=lambda i: -score[i])
    return order[:k], score


def main():
    header, rows = load(sys.argv[1])
    top, score = pick(header, rows)
    print("Twelve methods to deep-review first (ranked by size/complexity and "
          "data-access-to-foreign-classes metrics; no goal values were consulted):")
    for i in top:
        print(f"  row {i}: score={score[i]:.3f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": top}))


if __name__ == "__main__":
    main()
