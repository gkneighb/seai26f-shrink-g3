import csv
import sys
import json
import math


def load(path, only=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    if only:
        rows = [rows[i] for i in only if 0 <= i < len(rows)]
    return header, rows


def analyse(header, rows):
    goal = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")][0]
    ign = {i for i, h in enumerate(header) if h.endswith("X")}
    data = []
    for r in rows:
        if len(r) != len(header) or r[goal].strip() == "?":
            continue
        try:
            y = float(r[goal])
        except ValueError:
            continue
        data.append((r, y))
    ys = [y for _, y in data]
    n = len(ys)
    mean = sum(ys) / n
    var = sum((y - mean) ** 2 for y in ys) / max(1, n - 1)
    cands = []
    for c, h in enumerate(header):
        if c == goal or c in ign:
            continue
        groups = {}
        for r, y in data:
            v = r[c].strip()
            if v == "?":
                continue
            groups.setdefault(v, []).append(y)
        best = None
        for v, g in groups.items():
            k = len(g)
            rest = n - k
            if k < 3 or rest < 3:
                continue
            mg = sum(g) / k
            mr = (sum(ys) - sum(g)) / rest
            se = math.sqrt(var / k + var / rest) or 1e-12
            t = (mg - mr) / se
            if best is None or t > best[0]:
                best = (t, v, mg, mr, k)
        if best and best[0] > 0:
            cands.append((best[0], h, best))
    cands.sort(reverse=True)
    return header[goal], mean, cands


def main():
    path = sys.argv[1]
    only = [int(a) for a in sys.argv[2:]] or None
    header, rows = load(path, only)
    gname, mean, cands = analyse(header, rows)
    print(f"Overall mean {gname}: {mean:.4g}")
    print("Settings most associated with high cost (mean cost with value vs without):")
    factors = []
    for t, h, (tt, v, mg, mr, k) in cands[:6]:
        print(f"  {h} = {v}: mean {mg:.4g} vs {mr:.4g} (n={k}, t={tt:.2f})")
        factors.append({"column": h, "value": v})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
