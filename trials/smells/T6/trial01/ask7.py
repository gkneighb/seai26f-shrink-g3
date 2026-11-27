import sys, json
from ezr import csv


def fnum(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return 0.0


def pct(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    n = max(len(vals) - 1, 1)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        p = ((i + j) / 2) / n
        for k in range(i, j + 1):
            out[order[k]] = p
        i = j + 1
    return out


def pick(path, only=None, k=12):
    rows = list(csv(path))
    names, data = rows[0], rows[1:]
    data = [list(r) + ["?"] * (len(names) - len(r)) for r in data]
    idx = list(range(len(data))) if only is None else only
    lm_cols = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method"]
    fe_cols = ["ATFD_method", "FDP_method", "CINT_method", "CFNAMM_method", "FANOUT_method"]

    def part(cols, invert=()):
        tot = [0.0] * len(idx)
        c = 0
        for n in cols:
            if n in names:
                a = names.index(n)
                p = pct([fnum(data[r][a]) for r in idx])
                tot = [t + x for t, x in zip(tot, p)]
                c += 1
        for n in invert:
            if n in names:
                a = names.index(n)
                p = pct([fnum(data[r][a]) for r in idx])
                tot = [t + (1 - x) for t, x in zip(tot, p)]
                c += 1
        return [t / max(c, 1) for t in tot]

    lm = part(lm_cols)
    fe = part(fe_cols, invert=("LAA_method",))
    sc = []
    for j, r in enumerate(idx):
        s = lm[j] + fe[j] + min(lm[j], fe[j])
        sc.append((-s, r))
    sc.sort()
    return [r for _, r in sc[:k]]


def main():
    only = None
    if len(sys.argv) > 2:
        only = [int(x) for a in sys.argv[2:] for x in a.replace(",", " ").split()]
    picks = pick(sys.argv[1], only)
    print("Twelve methods to deep-review, most suspicious first")
    print("(ranked from size/coupling metrics only; no goal values were looked at):")
    print(", ".join(str(r) for r in picks))
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
