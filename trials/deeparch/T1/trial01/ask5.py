import csv
import json
import math
import sys
from collections import defaultdict


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def analyse(header, rows):
    goal_name = "Aws-theano-"
    gi = header.index(goal_name)
    data = []
    for r in rows:
        try:
            y = float(r[gi])
        except (ValueError, IndexError):
            continue
        data.append((r, y))
    if not data:
        return []
    ys = sorted(y for _, y in data)
    cut = ys[int(len(ys) * 0.75)]
    exp = [(r, y) for r, y in data if y >= cut]
    base = len(exp) / len(data)
    overall_mean = sum(ys) / len(ys)
    print("Rows: %d, cost mean %.4g, median %.4g, max %.4g" % (
        len(data), overall_mean, ys[len(ys) // 2], ys[-1]))
    print("Expensive = cost >= %.4g (top quartile, %d runs)" % (cut, len(exp)))

    cands = []
    for ci, name in enumerate(header):
        if ci == gi or name.endswith("X"):
            continue
        groups = defaultdict(list)
        for r, y in data:
            if ci < len(r) and r[ci] != "?":
                groups[r[ci]].append(y)
        for v, vs in groups.items():
            n = len(vs)
            if n < max(3, 0.02 * len(data)):
                continue
            prec = sum(1 for y in vs if y >= cut) / n
            mean = sum(vs) / n
            score = (prec - base) * math.sqrt(n)
            if prec > base * 1.3 and mean > overall_mean:
                cands.append((score, name, v, n, prec, mean))
    cands.sort(reverse=True)
    chosen = []
    used = set()
    for c in cands:
        if c[1] in used:
            continue
        used.add(c[1])
        chosen.append(c)
        if len(chosen) == 6:
            break
    print("\nValues most associated with expensive runs:")
    for score, name, v, n, prec, mean in chosen:
        print("  %s = %s: %d runs, %.0f%% expensive (baseline %.0f%%), mean cost %.4g"
              % (name, v, n, prec * 100, base * 100, mean))
    return chosen


def main():
    header, rows = load(sys.argv[1])
    chosen = analyse(header, rows)
    factors = [{"column": c[1], "value": c[2]} for c in chosen]
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
