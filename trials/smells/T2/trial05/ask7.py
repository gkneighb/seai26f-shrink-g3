import sys
import json
from ask1 import load
from ask2 import val, is_missing

KEY = ["LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
       "MAXNESTING_method", "NOLV_method", "CINT_method", "CFNAMM_method",
       "FANOUT_method", "CC_method"]


def heuristic(header, rows):
    """Score each row from size/complexity/coupling metrics only (no goal columns)."""
    idx = {h: i for i, h in enumerate(header)}
    kidx = [idx[k] for k in KEY if k in idx]
    cols = {}
    for i in kidx:
        vals = [val(r[i]) if i < len(r) and not is_missing(r[i]) else 0.0 for r in rows]
        mn, mx = min(vals), max(vals)
        cols[i] = (vals, mn, (mx - mn) or 1.0)
    scores = []
    for n in range(len(rows)):
        s = sum((cols[i][0][n] - cols[i][1]) / cols[i][2] for i in kidx)
        scores.append((s, n))
    return scores


def main():
    header, rows = load(sys.argv[1])
    scores = heuristic(header, rows)
    scores.sort(key=lambda t: (-t[0], t[1]))
    picks = [n for _, n in scores[:12]]
    print("Twelve methods to deep-review first (ranked by size, complexity, nesting and coupling metrics; "
          "no goal labels were inspected):")
    for s, n in scores[:12]:
        print(f"row {n}: heuristic={s:.3f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
