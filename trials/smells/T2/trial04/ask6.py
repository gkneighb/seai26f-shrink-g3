import sys
import json

from ask1 import load, num, pct_ranks, score_rows
from ask2 import feature_columns, GOALS
from ask4 import POS, NEG

MAX_REASONS = 5


def explain(path, a, b):
    header, rows = load(path)
    scores, h, lm, fe = score_rows(header, rows)
    sa, sb = scores[a], scores[b]
    better = "a" if sa >= sb else "b"
    bi, wi = (a, b) if better == "a" else (b, a)

    cands = []
    for c in feature_columns(header):
        name = header[c]
        va = rows[a][c] if c < len(rows[a]) else "?"
        vb = rows[b][c] if c < len(rows[b]) else "?"
        na, nb = num(va), num(vb)
        if na is None or nb is None or na == nb:
            continue
        vals = [num(r[c]) if c < len(r) else None for r in rows]
        pr = pct_ranks(vals)
        gap = pr[bi] - pr[wi]  # positive: better row is higher
        if name in NEG:
            gap = -gap
        direction_ok = gap > 0
        in_smell = name in POS or name in NEG
        cands.append((0 if (in_smell and direction_ok) else 1, -abs(gap), name, va, vb, gap))
    cands.sort()
    chosen = cands[:MAX_REASONS]
    reasons = [{"column": n, "a": va, "b": vb} for _, _, n, va, vb, _ in chosen]

    print(f"Row {a} vs row {b}: row {better.upper() and (a if better == 'a' else b)} "
          f"is the stronger smell candidate.")
    for g in GOALS:
        if g in header:
            i = header.index(g)
            print(f"  {g}: row {a} = {rows[a][i]}, row {b} = {rows[b][i]}")
    print(f"  heuristic smell score: row {a} = {h[a]:.3f}, row {b} = {h[b]:.3f}")
    print("What the author can act on (metrics that differ most):")
    for _, _, n, va, vb, gap in chosen:
        if n in NEG:
            hint = "lower is smellier" 
        elif n in POS:
            hint = "higher is smellier"
        else:
            hint = "context metric"
        print(f"  {n}: row {a} = {va}, row {b} = {vb} ({hint})")
    print("Suggestions: split long methods, reduce nesting and branching, "
          "and move logic that touches other classes' data into those classes.")
    return {"better": better, "reasons": reasons}


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    res = explain(path, a, b)
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
