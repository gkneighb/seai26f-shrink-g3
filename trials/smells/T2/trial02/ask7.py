import sys
import json

from ask1 import load, num

PROXIES = ["LOC_method", "CYCLO_method", "ATFD_method", "FANOUT_method",
           "MAXNESTING_method", "NOLV_method", "CFNAMM_method", "CINT_method"]


def pct_ranks(vals):
    idx = [(v, n) for n, v in enumerate(vals) if v is not None]
    idx.sort()
    out = {}
    m = max(len(idx) - 1, 1)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1][0] == idx[i][0]:
            j += 1
        r = (i + j) / 2 / m
        for k in range(i, j + 1):
            out[idx[k][1]] = r
        i = j + 1
    return out


def pick(path, k=12):
    header, rows = load(path)
    cols = [header.index(n) for n in PROXIES if n in header]
    total = [0.0] * len(rows)
    for c in cols:
        vals = [num(r[c]) if c < len(r) else None for r in rows]
        rk = pct_ranks(vals)
        for n, v in rk.items():
            total[n] += v
    order = sorted(range(len(rows)), key=lambda n: (-total[n], n))
    return order[:k], total


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    picks, total = pick(sys.argv[1])
    print("Twelve methods to deep-review (ranked by size, complexity, nesting "
          "and coupling metrics only; no goal values were looked at):")
    for n in picks:
        print(f"row {n}: combined score {total[n]:.3f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
