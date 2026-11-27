import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[0], rows[1:]


def goal_columns(header):
    cols = []
    for i, name in enumerate(header):
        name = name.strip()
        if name.endswith("X"):
            continue
        if name[:1].isupper() and name.endswith(("-", "+")):
            cols.append((i, name, -1 if name.endswith("+") else 1))
    return cols


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def rank(header, data, subset=None):
    goals = goal_columns(header)
    cands = []
    for idx, r in enumerate(data):
        if subset is not None and idx not in subset:
            continue
        vals = []
        for i, _, _ in goals:
            v = to_num(r[i]) if i < len(r) else None
            if v is None:
                vals = None
                break
            vals.append(v)
        if vals is not None:
            cands.append((idx, vals))
    if not cands:
        return goals, []
    n = len(goals)
    lo = [min(c[1][j] for c in cands) for j in range(n)]
    hi = [max(c[1][j] for c in cands) for j in range(n)]
    scored = []
    for idx, vals in cands:
        s = 0.0
        for j in range(n):
            span = hi[j] - lo[j]
            x = (vals[j] - lo[j]) / span if span > 0 else 0.0
            if goals[j][2] == -1:
                x = 1 - x
            s += x * x
        scored.append((math.sqrt(s / n), idx, vals))
    scored.sort(key=lambda t: (t[0], t[1]))
    return goals, scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(a) for a in sys.argv[2:])
        except ValueError:
            subset = None
    goals, scored = rank(header, data, subset)
    print("Plans ranked by closeness to the ideal (lowest effort, months, defects, risk together).")
    print("Score 0 = best on all goals, 1 = worst.")
    top = scored[:5]
    names = [g[1] for g in goals]
    for s, idx, vals in top:
        detail = ", ".join(f"{n}={v:g}" for n, v in zip(names, vals))
        print(f"row {idx}: score={s:.4f}  {detail}")
    print("RESULT " + json.dumps({"best": [idx for _, idx, _ in top]}))


if __name__ == "__main__":
    main()
