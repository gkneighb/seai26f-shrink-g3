import csv
import sys
import json
import math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def goal_columns(header):
    goals = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            if h[0].isupper():
                goals.append((i, h, h.endswith("+")))
    return goals


def distance(row, goals, ranges):
    total, n = 0.0, 0
    for i, name, maxi in goals:
        v = to_num(row[i]) if i < len(row) else None
        if v is None:
            continue
        lo, hi = ranges[i]
        span = (hi - lo) or 1.0
        norm = (hi - v) / span if maxi else (v - lo) / span
        total += norm * norm
        n += 1
    return math.sqrt(total / n) if n else float("inf")


def analyse(path, a, b):
    header, data = load(path)
    goals = goal_columns(header)
    ranges = {}
    for i, name, maxi in goals:
        vals = [to_num(r[i]) for r in data if i < len(r)]
        vals = [v for v in vals if v is not None]
        ranges[i] = (min(vals), max(vals)) if vals else (0.0, 1.0)
    ra, rb = data[a], data[b]
    da, db = distance(ra, goals, ranges), distance(rb, goals, ranges)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)

    reasons = []
    lines = []
    for i, name, maxi in goals:
        va, vb = to_num(ra[i]), to_num(rb[i])
        if va is None or vb is None or va == vb:
            continue
        a_wins = (va > vb) if maxi else (va < vb)
        if (a_wins and better == "a") or (not a_wins and better == "b"):
            reasons.append({"column": name, "a": ra[i], "b": rb[i]})
            wv, lv = (ra[i], rb[i]) if better == "a" else (rb[i], ra[i])
            lines.append("  - %s: plan %s has %s versus %s (%s is better)" % (
                name, better.upper(), wv, lv, "higher" if maxi else "lower"))
    if not reasons:
        for i, name, maxi in goals:
            reasons.append({"column": name, "a": ra[i], "b": rb[i]})

    other = "b" if better == "a" else "a"
    print("Comparison of plan A (row %d) and plan B (row %d)" % (a, b))
    print("Scores use each goal scaled 0 (best in data) to 1 (worst); lower overall is better.")
    print("Plan A score: %.3f   Plan B score: %.3f" % (da, db))
    if better == "a":
        print("The data supports your choice: plan A is better than plan B.")
    else:
        print("The data does not support your choice: plan B is better than plan A.")
    print("Reasons (goals where plan %s beats plan %s):" % (better.upper(), other.upper()))
    for l in lines:
        print(l)
    return {"better": better, "reasons": reasons}


def main():
    path = sys.argv[1]
    a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    result = analyse(path, a, b)
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
