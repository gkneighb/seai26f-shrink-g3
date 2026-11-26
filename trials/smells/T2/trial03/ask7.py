import sys
import json

from ask1 import load, num, percentile_ranks

METRICS = ["LOC_method", "CYCLO_method", "ATFD_method", "MAXNESTING_method",
           "FANOUT_method", "CINT_method", "FDP_method", "NOLV_method"]


def pick(header, rows, k=12):
    col = {h: i for i, h in enumerate(header)}
    n = len(rows)
    score = [0.0] * n
    for name in METRICS:
        i = col.get(name)
        if i is None:
            continue
        vals = [num(r[i]) if i < len(r) else None for r in rows]
        pr = percentile_ranks(vals)
        for r in range(n):
            if vals[r] is not None:
                score[r] += pr[r]
    order = sorted(range(n), key=lambda r: (-score[r], r))
    return order[:k], score


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    top, score = pick(header, rows)
    print("Twelve methods to deep-review (best first), chosen without looking at any "
          "smell labels, by combined size, complexity, nesting and coupling "
          "(LOC, CYCLO, ATFD, MAXNESTING, FANOUT, CINT, FDP, NOLV) percentile ranks:")
    col = {h: i for i, h in enumerate(header)}
    for r in top:
        parts = []
        for name in ("LOC_method", "CYCLO_method", "ATFD_method", "FANOUT_method"):
            i = col.get(name)
            parts.append(f"{name.split('_')[0]}={rows[r][i] if i is not None and i < len(rows[r]) else '?'}")
        print(f"row {r}: score={score[r]:.2f} " + " ".join(parts))
    print("RESULT " + json.dumps({"labelled": [], "picks": top}))


if __name__ == "__main__":
    main()
