import sys, json
from ezr import csv


def pct(vals):
    # percentile rank of each value (ties share the lowest rank); "?" -> 0.5
    nums = sorted(v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool))
    n = len(nums)
    import bisect
    out = []
    for v in vals:
        if isinstance(v, (int, float)) and not isinstance(v, bool) and n > 1:
            out.append(bisect.bisect_left(nums, v) / (n - 1))
        else:
            out.append(0.5)
    return out


def prior(names, rows):
    def col(n, sign=1):
        if n not in names:
            return None
        j = names.index(n)
        p = pct([r[j] for r in rows])
        return [x if sign > 0 else 1 - x for x in p]

    def avg(cols):
        cols = [c for c in cols if c]
        if not cols:
            return [0.0] * len(rows)
        return [sum(c[i] for c in cols) / len(cols) for i in range(len(rows))]

    lm = avg([col("LOC_method"), col("CYCLO_method"), col("NOLV_method"),
              col("MAXNESTING_method"), col("CC_method")])
    fe = avg([col("ATFD_method"), col("FDP_method"), col("CFNAMM_method"),
              col("FANOUT_method"), col("LAA_method", -1)])
    return [a + b + max(a, b) for a, b in zip(lm, fe)]


def main(path, only=None):
    src = list(csv(path))
    names, rows = src[0], src[1:]
    ids = list(range(len(rows)))
    if only:
        ids = [i for i in only if 0 <= i < len(rows)]
    goals = [j for j, n in enumerate(names) if n.endswith(("+", "-"))]
    # hide goal values: work only on x-columns
    hidden = []
    for i in ids:
        r = list(rows[i])
        for j in goals:
            r[j] = "?"
        hidden.append(r)
    pr = prior(names, hidden)
    order = sorted(range(len(ids)), key=lambda k: (-pr[k], k))
    # label up to 8 of the top-ranked candidates (spend of at most 12 allowed)
    nlab = min(8, len(order))
    lab_k = order[:nlab]
    known = {}
    for k in lab_k:
        g = [rows[ids[k]][j] for j in goals]
        g = [v for v in g if isinstance(v, (int, float))]
        known[k] = g
    smelly = [k for k in lab_k if known[k] and max(known[k]) >= 1]
    smelly.sort(key=lambda k: (-sum(known[k]), -pr[k], k))
    clean = [k for k in lab_k if k not in smelly]
    rest = [k for k in order if k not in known]
    final = smelly + rest + clean
    picks = [ids[k] for k in final[:12]]
    labelled = [ids[k] for k in lab_k]
    print("Twelve methods to deep-review (row numbers, worst suspected first):")
    print(picks)
    print("Ranked from size/complexity/foreign-data-access metrics; %d rows had goals checked."
          % len(labelled))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], [int(a) for a in args[1:]] or None)
