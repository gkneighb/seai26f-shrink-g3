import sys
import json

from ask1 import load, num, ranks, score_rows
from ask4 import POS, NEG, GOALS


def explain(rows, a, b):
    scores = score_rows(rows)
    better = "a" if scores[a] >= scores[b] else "b"
    hi, lo = (a, b) if better == "a" else (b, a)
    items = []
    for c in POS + NEG:
        if c not in rows[0]:
            continue
        rk = ranks([num(r.get(c)) for r in rows])
        sign = 1 if c in POS else -1
        contrib = sign * (rk[hi] - rk[lo])
        if rows[a].get(c) != rows[b].get(c):
            items.append((abs(contrib), contrib, c))
    items.sort(key=lambda t: -t[0])
    reasons = []
    for g in GOALS:
        if g in rows[0] and rows[a].get(g) != rows[b].get(g):
            reasons.append(g)
    for mag, contrib, c in items[:5]:
        reasons.append(c)
    return better, scores, reasons, items


def main():
    rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, scores, reasons, items = explain(rows, a, b)
    win = a if better == "a" else b
    print(f"Row {win} is the smellier method (row a={a}: score {scores[a]:.3f}, "
          f"row b={b}: score {scores[b]:.3f}).")
    print("What the author can act on (columns where the two methods differ):")
    for c in reasons:
        print(f"  {c}: row {a} = {rows[a].get(c)}, row {b} = {rows[b].get(c)}")
    print("Reduce size, complexity, nesting, local variables and foreign-data access "
          "to lower the smell score.")
    out = {"better": better,
           "reasons": [{"column": c, "a": rows[a].get(c), "b": rows[b].get(c)}
                       for c in reasons]}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
