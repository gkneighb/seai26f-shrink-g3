import csv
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


def goal_columns(header):
    goals = []
    for i, h in enumerate(header):
        if h[-1] in "+-" and h[0].isupper():
            goals.append((i, h, 1 if h[-1] == "+" else -1))
    return goals


def norms(rows, goals):
    out = {}
    for i, _, _ in goals:
        vals = [num(r[i]) for r in rows if i < len(r)]
        vals = [v for v in vals if v is not None]
        lo, hi = (min(vals), max(vals)) if vals else (0, 1)
        out[i] = (lo, hi)
    return out


def normalise(v, lo, hi):
    return 0.0 if hi == lo else (v - lo) / (hi - lo)


def loss(x, y):
    # continuous domination: how much worse x is than y (lists of utilities, lower = better)
    n = len(x)
    if n == 0:
        return 0.0
    return sum(-math.exp((xi - yi) / n) for xi, yi in zip(x, y)) / n * -1


def analyse(path, ia, ib):
    header, rows = load(path)
    goals = goal_columns(header)
    nm = norms(rows, goals)
    ra, rb = rows[ia], rows[ib]
    used, xa, xb = [], [], []
    for i, h, sgn in goals:
        va, vb = num(ra[i]), num(rb[i])
        if va is None or vb is None:
            continue
        lo, hi = nm[i]
        na, nb = normalise(va, lo, hi), normalise(vb, lo, hi)
        if sgn > 0:
            na, nb = 1 - na, 1 - nb
        used.append((i, h, na, nb))
        xa.append(na)
        xb.append(nb)
    la, lb = loss(xa, xb), loss(xb, xa)
    better = "a" if la < lb else "b"
    if la == lb:
        better = "a" if sum(xa) <= sum(xb) else "b"
    reasons = []
    for i, h, na, nb in used:
        diff = (nb - na) if better == "a" else (na - nb)
        if diff > 0:
            reasons.append((diff, h, ra[i], rb[i]))
    reasons.sort(reverse=True)
    winner, loser = (ia, ib) if better == "a" else (ib, ia)
    print(f"Plan {better.upper()} (row {winner}) is recommended over row {loser}.")
    print("Reasons, judged on the goals (lower is better unless marked +):")
    for diff, h, va, vb in reasons:
        print(f"- {h}: plan A = {va}, plan B = {vb} "
              f"(plan {better.upper()} better by {diff*100:.0f}% of the observed range)")
    if not reasons:
        print("- No single goal clearly favours it; the choice rests on the overall trade-off.")
    result = {
        "better": better,
        "reasons": [{"column": h, "a": va, "b": vb} for _, h, va, vb in reasons],
    }
    return result


def main():
    import json
    path = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    result = analyse(path, ia, ib)
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
