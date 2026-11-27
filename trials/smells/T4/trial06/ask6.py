import sys
import json

from ask1 import load, num
from ask2 import to_float, guess
from ask4 import heuristic
from ask5 import analyse


def row_score(header, rows, n, guesses):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    vals = [to_float(rows[n][i]) if i < len(rows[n]) else float("nan") for i in goals]
    if any(v == v for v in vals):
        return sum(v for v in vals if v == v), "actual"
    g = guesses.get(str(n), {})
    return float(sum(g.values())), "predicted"


def main():
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    guesses = guess(header, rows, [a, b])
    sa, ka = row_score(header, rows, a, guesses)
    sb, kb = row_score(header, rows, b, guesses)
    H = heuristic(header, rows)
    if sa != sb:
        better = "a" if sa > sb else "b"
    else:
        better = "a" if H[a] >= H[b] else "b"
    bi, wi = (a, b) if better == "a" else (b, a)

    cands = analyse(header, rows)
    order = []
    for c in cands:
        col = c[1]["column"]
        if col not in order:
            order.append(col)
    for col in ["LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
                "MAXNESTING_method", "CINT_method"]:
        if col in header and col not in order:
            order.append(col)

    idx = {h: i for i, h in enumerate(header)}
    reasons = []
    for col in order:
        i = idx[col]
        va = rows[a][i] if i < len(rows[a]) else "?"
        vb = rows[b][i] if i < len(rows[b]) else "?"
        if va != vb:
            reasons.append({"column": col, "a": va, "b": vb})
        if len(reasons) >= 5:
            break

    print(f"Row a ({ka} smell count {sa:g}) vs row b ({kb} smell count {sb:g}).")
    print(f"Row {bi} is the stronger smell candidate (more likely long method / feature envy); "
          f"row {wi} is cleaner.")
    print("What the author can act on (metrics that most separate smelly methods and differ here):")
    for r in reasons:
        print(f"  {r['column']}: row {a} = {r['a']}, row {b} = {r['b']}")
    print("Reduce these (shorter, less branching, fewer accesses to foreign data) to lower the flag risk.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
