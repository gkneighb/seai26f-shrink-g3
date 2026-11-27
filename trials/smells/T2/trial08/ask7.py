import sys
import json

from ask1 import load, num

POS = ["LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
       "MAXNESTING_method", "CM_method", "NOLV_method", "FANOUT_method",
       "CINT_method", "CC_method", "NOP_method"]


def rank(header, rows):
    idx = [header.index(h) for h in POS if h in header]
    stats = {}
    for i in idx:
        vals = [num(r[i]) for r in rows if i < len(r)]
        vals = [v for v in vals if v is not None]
        if vals and max(vals) > min(vals):
            stats[i] = (min(vals), max(vals))
    laa = header.index("LAA_method") if "LAA_method" in header else None
    scores = []
    for n, r in enumerate(rows):
        s = 0.0
        for i, (lo, hi) in stats.items():
            v = num(r[i]) if i < len(r) else None
            if v is not None:
                s += (v - lo) / (hi - lo)
        if laa is not None and laa < len(r):
            v = num(r[laa])
            if v is not None:
                s += 0.5 * (1 - min(max(v, 0.0), 1.0))
        scores.append((s, n))
    scores.sort(key=lambda t: (-t[0], t[1]))
    return scores


def main():
    header, rows = load(sys.argv[1])
    scores = rank(header, rows)[:12]
    picks = [n for _, n in scores]
    print("Twelve methods to deep-review (ranked by size, complexity, nesting "
          "and foreign-data coupling metrics; no goal labels were inspected):")
    for s, n in scores:
        print(f"row {n}: score {s:.2f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
