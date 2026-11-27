import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:]]
    return header, data


def num(v):
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def goals_of(header):
    out = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-" and h[0].isupper():
            out.append((i, h, 1 if h[-1] == "+" else -1))
    return out


def score(row, goals, ranges):
    total, n = 0.0, 0
    for i, h, w in goals:
        v = num(row[i]) if i < len(row) else None
        if v is None:
            continue
        lo, hi = ranges[i]
        x = (v - lo) / (hi - lo) if hi > lo else 0.0
        if w > 0:
            x = 1 - x
        total += x
        n += 1
    return total / n if n else 1.0


def analyse(path, a, b):
    header, data = load(path)
    goals = goals_of(header)
    ranges = {}
    for i, h, w in goals:
        vals = [num(r[i]) for r in data if i < len(r) and num(r[i]) is not None]
        ranges[i] = (min(vals), max(vals)) if vals else (0, 0)
    ra, rb = data[a], data[b]
    sa, sb = score(ra, goals, ranges), score(rb, goals, ranges)
    better = "a" if sa <= sb else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    reasons = []
    for i, h, w in goals:
        vw, vl = num(win[i]), num(lose[i])
        if vw is None or vl is None:
            continue
        if (vw - vl) * w > 0:
            reasons.append(i)
    if not reasons:
        for i, h, w in goals:
            if ra[i] != rb[i]:
                reasons.append(i)
    print("Comparing plan A (row %d) with plan B (row %d)" % (a, b))
    print("Normalised loss over goals (0 best, 1 worst): A=%.3f B=%.3f" % (sa, sb))
    print("Plan %s is recommended." % better.upper())
    for i in reasons:
        h = header[i]
        direction = "higher is better" if h[-1] == "+" else "lower is better"
        print("- %s (%s): A=%s, B=%s" % (h, direction, ra[i], rb[i]))
    out = {"better": better,
           "reasons": [{"column": header[i], "a": ra[i], "b": rb[i]} for i in reasons]}
    print("RESULT " + json.dumps(out))


def main():
    path = sys.argv[1]
    a = int(sys.argv[2])
    b = int(sys.argv[3])
    analyse(path, a, b)


if __name__ == "__main__":
    main()
