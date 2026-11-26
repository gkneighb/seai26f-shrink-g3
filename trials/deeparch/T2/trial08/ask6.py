import json
import math
import sys

from ask1 import load, to_num
from ask2 import goal_cols, feature_cols, predict
from ask5 import analyse as expensive_factors


def bill(header, rows, i, goal):
    r = rows[i]
    return to_num(r[goal]) if goal < len(r) else None


def in_factor(f, v):
    if v is None:
        return False
    if "value" in f:
        return v == f["value"]
    return f["lo"] <= v <= f["hi"]


def raw(rows, i, c):
    return rows[i][c] if c < len(rows[i]) else "?"


def main():
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    goals = goal_cols(header)
    goal = header.index("Aws-theano-")
    feats = feature_cols(header, goals)

    va, vb = bill(header, rows, a, goal), bill(header, rows, b, goal)
    est = {}
    missing = {i for i, v in ((a, va), (b, vb)) if v is None}
    if missing:
        g = predict(header, rows, missing)
        for t, d in g.items():
            est[t] = d.get(header[goal])
    if va is None:
        va = est.get(a)
    if vb is None:
        vb = est.get(b)
    kind = "estimated" if missing else "actual"
    print(f"Row {a}: bill {va} ; row {b}: bill {vb} ({kind}, lower is better)")
    if va is None or vb is None:
        better = "a"
    else:
        better = "a" if va <= vb else "b"
    win, lose = (a, b) if better == "a" else (b, a)
    print(f"Launch row {win} rather than row {lose}.")

    reasons = []
    used = set()
    factors = expensive_factors(header, rows)
    for f in factors:
        c = header.index(f["column"])
        ia = in_factor(f, to_num(raw(rows, a, c)))
        ib = in_factor(f, to_num(raw(rows, b, c)))
        if ia != ib and c not in used:
            used.add(c)
            reasons.append((c, f"row {lose if (ia if lose == a else ib) else win} "
                               f"is in the expensive range of {f['column']}"))
    if not reasons:
        scored = []
        for c in feats:
            col = [to_num(r[c]) for r in rows if c < len(r)]
            col = [x for x in col if x is not None]
            if len(col) < 2:
                continue
            m = sum(col) / len(col)
            s = math.sqrt(sum((x - m) ** 2 for x in col) / len(col)) or 1.0
            xa, xb = to_num(raw(rows, a, c)), to_num(raw(rows, b, c))
            if xa is None or xb is None or xa == xb:
                continue
            scored.append((abs(xa - xb) / s, c))
        scored.sort(reverse=True)
        for _, c in scored[:3]:
            reasons.append((c, "largest difference between the configs"))
    for c, why in reasons:
        print(f"  {header[c]}: a={raw(rows, a, c)} b={raw(rows, b, c)} ({why})")
    out = [{"column": header[c], "a": raw(rows, a, c), "b": raw(rows, b, c)}
           for c, _ in reasons]
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main()
