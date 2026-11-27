import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def goal_indices(header):
    return [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]


def to_num(s):
    if s == "?":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def ranges(data, idxs):
    out = {}
    for i in idxs:
        vals = [to_num(r[i]) for r in data if i < len(r)]
        vals = [v for v in vals if v is not None]
        out[i] = (min(vals), max(vals)) if vals else (0.0, 1.0)
    return out


def norm(v, lo, hi):
    if v is None:
        return None
    return 0.0 if hi == lo else (v - lo) / (hi - lo)


def compare(header, data, ra, rb):
    gi = goal_indices(header)
    rg = ranges(data, gi)
    n = len(gi)
    s1 = s2 = 0.0
    detail = []
    for i in gi:
        lo, hi = rg[i]
        x = norm(to_num(data[ra][i]), lo, hi)
        y = norm(to_num(data[rb][i]), lo, hi)
        if x is None or y is None:
            continue
        w = -1 if header[i].endswith("-") else 1
        s1 += -math.exp(w * (x - y) / n)
        s2 += -math.exp(w * (y - x) / n)
        detail.append((i, x, y, w))
    better = "a" if s1 / n < s2 / n or s1 == s2 else "b"
    return better, detail


def main():
    path = sys.argv[1]
    ra, rb = int(sys.argv[2]), int(sys.argv[3])
    header, data = load(path)
    better, detail = compare(header, data, ra, rb)
    sign = 1 if better == "a" else -1
    reasons = []
    for i, x, y, w in detail:
        # gain for the winner: positive if winner is better on this goal
        diff = (y - x) if better == "a" else (x - y)
        gain = diff * (1 if w == -1 else -1)
        if gain > 0:
            reasons.append((gain, i))
    reasons.sort(reverse=True)
    names = {"a": ra, "b": rb}
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    print(f"Plan {better.upper()} (row {win}) is preferred over the other plan (row {lose}).")
    print("Reasons, judged on the project goals (lower is better for each):")
    out = []
    for gain, i in reasons:
        h = header[i]
        va, vb = data[ra][i], data[rb][i]
        vw, vl = (va, vb) if better == "a" else (vb, va)
        print(f"- {h[:-1]}: preferred plan {vw} versus {vl} for the other plan.")
        out.append({"column": h, "a": va, "b": vb})
    if not out:
        print("- The plans are very close on every goal; the preference is based on overall balance.")
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main()
