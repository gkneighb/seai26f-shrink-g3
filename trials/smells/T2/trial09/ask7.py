import sys
import json

from ask1 import load, to_num


def pct_ranks(vals):
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        r = (i + j) / 2.0 / max(1, n - 1)
        for k in range(i, j + 1):
            out[order[k]] = r
        i = j + 1
    return out


def column(header, rows, name):
    if name not in header:
        return None
    i = header.index(name)
    vals = []
    for r in rows:
        v = to_num(r[i]) if i < len(r) else None
        if v is None or v != v:
            v = 0.0
        vals.append(v)
    return vals


def rank_methods(header, rows):
    n = len(rows)
    lm_cols = ["LOC_method", "CYCLO_method", "NOLV_method", "MAXNESTING_method", "CC_method"]
    fe_cols = ["ATFD_method", "FDP_method", "CINT_method", "CDISP_method"]
    lm = [0.0] * n
    fe = [0.0] * n
    nl = nf = 0
    for c in lm_cols:
        v = column(header, rows, c)
        if v is None:
            continue
        p = pct_ranks(v)
        nl += 1
        lm = [a + b for a, b in zip(lm, p)]
    for c in fe_cols:
        v = column(header, rows, c)
        if v is None:
            continue
        p = pct_ranks(v)
        nf += 1
        fe = [a + b for a, b in zip(fe, p)]
    v = column(header, rows, "LAA_method")
    if v is not None:
        p = pct_ranks([-x for x in v])
        nf += 1
        fe = [a + b for a, b in zip(fe, p)]
    scores = []
    for i in range(n):
        a = lm[i] / nl if nl else 0.0
        b = fe[i] / nf if nf else 0.0
        scores.append((max(a, b) + 0.5 * (a + b), i))
    scores.sort(key=lambda s: (-s[0], s[1]))
    return scores


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    scores = rank_methods(header, rows)
    picks = [i for _, i in scores[:12]]
    print("Twelve methods to deep-review (ranked from size/complexity/coupling "
          "metrics only; no goal labels were inspected):")
    for s, i in scores[:12]:
        print(f"row {i}: score={s:.3f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
