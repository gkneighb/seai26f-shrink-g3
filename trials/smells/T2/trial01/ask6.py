import sys
import json

from ask1 import load, to_num, score_rows
from ask5 import explain


def main():
    if len(sys.argv) < 4:
        print("usage: script <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    goal_vals, scores = score_rows(header, rows)
    ka = (goal_vals[a], scores[a])
    kb = (goal_vals[b], scores[b])
    better = "a" if ka >= kb else "b"
    top, ns, n = explain(header, rows)

    def val(r, i):
        return r[i] if i < len(r) else ""

    reasons = []
    for sc, name, info in top:
        i = header.index(name)
        va, vb = val(rows[a], i), val(rows[b], i)
        if va != vb:
            reasons.append((name, va, vb, info[1]))
    if not reasons:
        for sc, name, info in top[:3]:
            i = header.index(name)
            reasons.append((name, val(rows[a], i), val(rows[b], i), info[1]))

    print("Row %d (a): smell flags=%g, score=%.3f" % (a, goal_vals[a], scores[a]))
    print("Row %d (b): smell flags=%g, score=%.3f" % (b, goal_vals[b], scores[b]))
    print("Row %s is the stronger smell candidate (flagged more strongly)."
          % (a if better == "a" else b))
    print("What the author can act on (metrics that best separate smelly from clean methods):")
    for name, va, vb, spec in reasons:
        if "value" in spec:
            cond = "smelly methods tend to have %s = %s" % (name, spec["value"])
        else:
            cond = "smelly methods tend to have %s in [%s, %s]" % (name, spec["lo"], spec["hi"])
        print("- %s: a=%s, b=%s (%s)" % (name, va, vb, cond))
    out = {"better": better,
           "reasons": [{"column": nm, "a": va, "b": vb} for nm, va, vb, _ in reasons]}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
