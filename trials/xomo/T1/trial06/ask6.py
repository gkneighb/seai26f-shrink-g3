import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[0], rows[1:]


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def goal_info(header):
    goals = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append((i, h, -1 if h.endswith("-") else 1))
    return goals


def compare(header, rows, a, b):
    goals = goal_info(header)
    ranges = {}
    for i, h, w in goals:
        vals = [num(r[i]) for r in rows if i < len(r) and r[i] != "?"]
        vals = [v for v in vals if v is not None]
        ranges[i] = (min(vals), max(vals)) if vals else (0, 1)

    def norm(i, s):
        v = num(s)
        if v is None or s == "?":
            return None
        lo, hi = ranges[i]
        return (v - lo) / (hi - lo) if hi > lo else 0.0

    ra, rb = rows[a], rows[b]
    pairs = []
    for i, h, w in goals:
        x, y = norm(i, ra[i]), norm(i, rb[i])
        if x is not None and y is not None:
            pairs.append((i, h, w, x, y))
    n = max(len(pairs), 1)
    sa = sum(-math.exp(w * (x - y) / n) for _, _, w, x, y in pairs) / n
    sb = sum(-math.exp(w * (y - x) / n) for _, _, w, x, y in pairs) / n
    better = "a" if sa <= sb else "b"

    reasons = []
    for i, h, w, x, y in pairs:
        if x == y:
            continue
        a_wins = (x - y) * w > 0
        if a_wins == (better == "a"):
            reasons.append((i, h, w, x, y))
    if not reasons:
        reasons = [p for p in pairs if p[3] != p[4]]
    return better, reasons, ra, rb


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    better, reasons, ra, rb = compare(header, rows, a, b)
    win, lose = (a, b) if better == "a" else (b, a)
    rw, rl = (ra, rb) if better == "a" else (rb, ra)
    print(f"Plan {better.upper()} (row {win}) is preferred over row {lose}.")
    print("Reasons (goals where the preferred plan is better; lower is better for '-' goals):")
    out = []
    for i, h, w, x, y in reasons:
        direction = "lower" if w < 0 else "higher"
        print(f"- {h[:-1]}: plan A = {ra[i]}, plan B = {rb[i]}; "
              f"the preferred plan has the {direction}, better value ({rw[i]} vs {rl[i]}).")
        out.append({"column": h, "a": ra[i], "b": rb[i]})
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main()
