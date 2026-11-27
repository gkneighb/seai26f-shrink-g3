import sys
from ezr import csv


def pct(vals):
    """Percentile rank of each value (ties share the average rank); '?' -> 0.5."""
    idx = [i for i, v in enumerate(vals) if isinstance(v, (int, float)) and not isinstance(v, bool)]
    idx.sort(key=lambda i: vals[i])
    out = [0.5] * len(vals)
    n = len(idx)
    j = 0
    while j < n:
        k = j
        while k + 1 < n and vals[idx[k + 1]] == vals[idx[j]]:
            k += 1
        r = (j + k) / 2 / max(1, n - 1)
        for m in range(j, k + 1):
            out[idx[m]] = r
        j = k + 1
    return out


def score_rows(rows, names):
    at = {n: i for i, n in enumerate(names)}
    cache = {}

    def col(n, inv=False):
        if n not in at:
            return None
        if n not in cache:
            cache[n] = pct([r[at[n]] for r in rows])
        p = cache[n]
        return [1 - x for x in p] if inv else p

    lm_cols = [col(n) for n in ("LOC_method", "CYCLO_method", "MAXNESTING_method",
                                "NOLV_method", "NOAV_method", "CM_method")]
    fe_cols = [col(n) for n in ("ATFD_method", "FDP_method", "CFNAMM_method",
                                "CINT_method", "FANOUT_method")] + [col("LAA_method", True)]
    lm_cols = [c for c in lm_cols if c]
    fe_cols = [c for c in fe_cols if c]
    scores = []
    for i in range(len(rows)):
        lm = sum(c[i] for c in lm_cols) / max(1, len(lm_cols))
        fe = sum(c[i] for c in fe_cols) / max(1, len(fe_cols))
        scores.append(max(lm, fe) + 0.1 * (lm + fe))
    return scores


def main(path):
    it = csv(path)
    names = next(it)
    rows = list(it)
    scores = score_rows(rows, names)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    picks = order[:12]
    print("Review these 12 methods first (row numbers, most suspicious first),")
    print("ranked from code metrics only (size/complexity for Long Method,")
    print("foreign-data access/low locality for Feature Envy); no goals were inspected:")
    for i in picks:
        print("  row %d  score %.3f" % (i, scores[i]))
    import json
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
