import csv
import json
import math
import sys
from collections import defaultdict


def num(s):
    try:
        f = float(s)
        return int(f) if f == int(f) else f
    except Exception:
        return s


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def analyze(header, rows, chosen):
    goal = len(header) - 1
    for i, h in enumerate(header):
        if h.endswith("-"):
            goal = i
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    data = []
    for idx, row in enumerate(rows):
        try:
            c = float(row[goal])
        except Exception:
            continue
        data.append((idx, row, c))
    costs = sorted(d[2] for d in data)
    n = len(costs)
    mean = sum(costs) / n
    if chosen:
        exp = {i for i, _, _ in data if i in chosen}
    else:
        thr = costs[int(0.75 * (n - 1))]
        exp = {i for i, _, c in data if c >= thr}
    E = len(exp)
    print(f"{n} runs; mean bill {mean:.4g}; {E} treated as expensive")
    cands = []
    for j, h in enumerate(header):
        if j == goal or j in ignore:
            continue
        groups = defaultdict(list)
        for idx, row, c in data:
            v = row[j].strip()
            if v == "?" or v == "":
                continue
            groups[v].append((idx, c))
        for v, items in groups.items():
            m = len(items)
            if m < 3:
                continue
            k = sum(1 for i, _ in items if i in exp)
            prec = k / m
            base = E / n
            if prec <= base:
                continue
            gm = sum(c for _, c in items) / m
            score = (prec - base) * math.sqrt(m)
            cands.append((score, h, v, m, prec, gm))
    cands.sort(reverse=True)
    out = []
    used = defaultdict(int)
    for score, h, v, m, prec, gm in cands:
        if used[h] >= 2:
            continue
        used[h] += 1
        out.append({"column": h, "value": num(v)})
        print(f"{h} = {v}: {m} runs, {prec:.0%} expensive, mean bill {gm:.4g}")
        if len(out) >= 6:
            break
    return out


def main():
    header, rows = load(sys.argv[1])
    chosen = set()
    for a in sys.argv[2:]:
        try:
            chosen.add(int(a))
        except ValueError:
            pass
    factors = analyze(header, rows, chosen)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
