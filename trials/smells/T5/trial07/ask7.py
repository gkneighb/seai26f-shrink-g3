import sys
from ezr import csv


def pct(vals, invert=False):
    # percentile rank of each value among all rows (0..1)
    idx = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    n = max(1, len(vals) - 1)
    j = 0
    while j < len(idx):
        k = j
        while k + 1 < len(idx) and vals[idx[k + 1]] == vals[idx[j]]:
            k += 1
        r = (j + k) / 2 / n
        for m in range(j, k + 1):
            out[idx[m]] = 1 - r if invert else r
        j = k + 1
    return out


def main(file):
    rows = list(csv(file))
    names, data = rows[0], rows[1:]
    at = {n: i for i, n in enumerate(names)}

    def col(name, invert=False):
        if name not in at:
            return None
        vals = []
        for r in data:
            v = r[at[name]]
            vals.append(v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0)
        return pct(vals, invert)

    def avg(cols):
        cols = [c for c in cols if c is not None]
        if not cols:
            return [0.0] * len(data)
        return [sum(c[i] for c in cols) / len(cols) for i in range(len(data))]

    lm = avg([col("LOC_method"), col("CYCLO_method"), col("MAXNESTING_method"),
              col("NOLV_method"), col("NOP_method")])
    fe = avg([col("ATFD_method"), col("LAA_method", True), col("FDP_method", True),
              col("CFNAMM_method"), col("CINT_method")])
    score = [max(a, b) + 0.25 * (a + b) for a, b in zip(lm, fe)]
    order = sorted(range(len(data)), key=lambda i: -score[i])
    picks = order[:12]
    print("Heuristic ranking (no goal values inspected) of methods most likely "
          "to be Long Method / Feature Envy; review these rows, best first:")
    for p in picks:
        print("row %d score %.3f (LM %.2f, FE %.2f)" % (p, score[p], lm[p], fe[p]))
    import json
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
