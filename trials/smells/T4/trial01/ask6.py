import sys
import json

from ask1 import load, num, score_rows
from ask5 import analyse


def goal_total(row, gi):
    s = 0.0
    seen = False
    for g in gi:
        v = num(row[g]) if g < len(row) else None
        if v is not None:
            seen = True
            s += 1.0 if v > 0 else 0.0
    return s if seen else None


def decide(header, rows, a, b):
    gi = [i for i, h in enumerate(header) if h.endswith("+")]
    ga = goal_total(rows[a], gi)
    gb = goal_total(rows[b], gi)
    if ga is not None and gb is not None and ga != gb:
        return ("a" if ga > gb else "b"), "goal"
    try:
        scores, _ = score_rows(header, rows)
        if scores[a] != scores[b]:
            return ("a" if scores[a] > scores[b] else "b"), "model"
    except Exception:
        pass
    return "a", "tie"


def main():
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    ra, rb = rows[a], rows[b]
    better, basis = decide(header, rows, a, b)
    res, pos, tot = analyse(header, rows)
    idx = {h: i for i, h in enumerate(header)}

    reasons = []
    lines = []
    for gain, name, bst in res:
        i = idx[name]
        va = ra[i] if i < len(ra) else "?"
        vb = rb[i] if i < len(rb) else "?"
        if va == vb:
            continue
        reasons.append({"column": name, "a": va, "b": vb})
        _, lo, hi, pin, pout, k = bst
        lines.append(f"  {name}: row {a} = {va}, row {b} = {vb} "
                     f"(smell rate {pin:.2f} when in [{lo:g}, {hi:g}], {pout:.2f} outside)")
        if len(reasons) >= 5:
            break

    gi = [i for i, h in enumerate(header) if h.endswith("+")]
    print(f"Comparing row {a} (a) and row {b} (b); 'better' = the one with more smells found "
          f"(goals are maximised), decided by {basis}.")
    for g in gi:
        print(f"  {header[g]}: a={ra[g] if g < len(ra) else '?'}, b={rb[g] if g < len(rb) else '?'}")
    print(f"Row {better} is better. Metrics that most explain the difference:")
    for l in lines:
        print(l)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
