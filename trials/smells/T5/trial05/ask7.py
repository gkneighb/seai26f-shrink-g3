import sys
from bisect import bisect_left, bisect_right
from json import dumps
from ezr import csv


def pct(vals):
    s = sorted(vals)
    n = len(s)
    return [((bisect_left(s, v) + bisect_right(s, v)) / 2) / n for v in vals]


def column(rows, at, flip=False):
    vals = [r[at] if isinstance(r[at], (int, float)) else 0 for r in rows]
    p = pct(vals)
    return [1 - x for x in p] if flip else p


def rank_rows(file):
    src = list(csv(file))
    names, rows = src[0], src[1:]
    idx = {n: i for i, n in enumerate(names)}

    def group(spec):
        cols = [column(rows, idx[n], f) for n, f in spec if n in idx]
        if not cols:
            return [0.0] * len(rows)
        return [sum(c[i] for c in cols) / len(cols) for i in range(len(rows))]

    lm = group([("LOC_method", False), ("CYCLO_method", False),
                ("MAXNESTING_method", False), ("NOLV_method", False),
                ("CM_method", False)])
    fe = group([("ATFD_method", False), ("FDP_method", False),
                ("LAA_method", True), ("CFNAMM_method", False),
                ("CINT_method", False)])
    score = [max(a, b) + 0.1 * (a + b) for a, b in zip(lm, fe)]
    order = sorted(range(len(rows)), key=lambda i: -score[i])
    return order, score


def main():
    order, score = rank_rows(sys.argv[1])
    picks = order[:12]
    print("Twelve methods to deep-review (heuristic, no goals inspected):")
    for i in picks:
        print("row %d score %.3f" % (i, score[i]))
    print("RESULT " + dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
