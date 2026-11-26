import csv
import json
import math
import random
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def goal_columns(header):
    return [(i, h[-1]) for i, h in enumerate(header)
            if h and h[-1] in "+-" and h[-1] != "X"]


def scores(header, rows):
    goals = goal_columns(header)
    vals = []
    for r in rows:
        vals.append([num(r[i]) if i < len(r) else None for i, _ in goals])
    lo, hi = [], []
    for j in range(len(goals)):
        col = [v[j] for v in vals if v[j] is not None]
        lo.append(min(col) if col else 0.0)
        hi.append(max(col) if col else 1.0)
    out = []
    for v in vals:
        s = 0.0
        for j, (_, sign) in enumerate(goals):
            if v[j] is None:
                d = 1.0
            else:
                span = (hi[j] - lo[j]) or 1.0
                d = (v[j] - lo[j]) / span
                if sign == "+":
                    d = 1 - d
            s += d * d
        out.append(math.sqrt(s / max(1, len(goals))))
    return out


def pick_rows(header, rows, allowed):
    """Choose up to 12 rows to inspect without looking at goals:
    prefer small projects (low KLOC), which tend to cost less."""
    cand = list(allowed)
    if len(cand) <= 12:
        return cand
    k = header.index("KLOC") if "KLOC" in header else None
    if k is not None:
        def key(i):
            v = num(rows[i][k])
            return v if v is not None else float("inf")
        cand.sort(key=key)
        return cand[:12]
    step = len(cand) / 12.0
    return [cand[int(j * step)] for j in range(12)]


def dense_ranks(vals, tol):
    order = sorted(vals, key=lambda kv: kv[1])
    ranks = {}
    rank = 0
    ref = None
    for name, s in order:
        if ref is None:
            ref = s
        elif s - ref > tol:
            rank += 1
            ref = s
        ranks[name] = rank
    return ranks


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    n = len(rows)
    sc = scores(header, rows)
    allowed = list(range(n))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                if p.isdigit() and int(p) < n:
                    sel.append(int(p))
        if sel:
            allowed = sel

    seen = pick_rows(header, rows, allowed)
    pick = min(seen, key=lambda i: sc[i])

    rng = random.Random(1)
    rnd = rng.sample(range(n), min(12, n))
    rnd_best = min(rnd, key=lambda i: sc[i])

    best = min(range(n), key=lambda i: sc[i])

    mean = sum(sc) / n
    std = math.sqrt(sum((s - mean) ** 2 for s in sc) / n)
    tol = 0.1 * std
    ranks = dense_ranks([("picker", sc[pick]), ("random", sc[rnd_best]),
                         ("best", sc[best])], tol)

    goals = goal_columns(header)
    print("Score = normalised distance to ideal over goals (0 best, lower is better)")
    print("Rows in data set: %d; median score %.3f" % (n, sorted(sc)[n // 2]))
    for name, i in (("picker (12 inspected)", pick),
                    ("random (best of 12)", rnd_best),
                    ("true best", best)):
        g = ", ".join("%s=%s" % (header[c], rows[i][c]) for c, _ in goals)
        print("%-22s row %d score %.3f  %s" % (name, i, sc[i], g))
    print("Picker inspected rows:", seen)
    print("Random rows:", rnd)
    print("Ranks (0 best, ties shared):", ranks)

    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
