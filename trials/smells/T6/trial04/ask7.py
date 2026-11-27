import sys, json
from ezr import Tbl, csv


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def pct(vals, sign=1):
    """Percentile rank of each value (0..1); sign=-1 flips so low is high."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: sign * vals[i])
    out = [0.0] * n
    for k, i in enumerate(order):
        out[i] = k / max(1, n - 1)
    return out


def column(t, name):
    at = t.cols.names.index(name)
    return [r[at] if num(r[at]) else 0 for r in t.rows]


def main(file):
    t = Tbl(csv(file))
    n = len(t.rows)
    lm_cols = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method"]
    fe_cols = [("ATFD_method", 1), ("FDP_method", 1), ("CFNAMM_method", 1),
               ("LAA_method", -1)]
    lm = [0.0] * n
    for name in lm_cols:
        for i, p in enumerate(pct(column(t, name))):
            lm[i] += p / len(lm_cols)
    fe = [0.0] * n
    for name, s in fe_cols:
        for i, p in enumerate(pct(column(t, name), s)):
            fe[i] += p / len(fe_cols)
    score = [max(lm[i], fe[i]) + 0.01 * (lm[i] + fe[i]) for i in range(n)]
    picks = sorted(range(n), key=lambda i: (-score[i], i))[:12]
    print("Twelve methods to deep-review (ranked from code metrics only; "
          "no goal values were looked at):")
    for i in picks:
        print("row %d: long-method signal %.2f, feature-envy signal %.2f"
              % (i, lm[i], fe[i]))
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
