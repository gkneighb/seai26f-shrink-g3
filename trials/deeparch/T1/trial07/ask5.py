import csv
import sys
import json
import math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def analyze(header, rows, focus):
    goal = None
    for i, h in enumerate(header):
        if h.endswith("-") and h[:1].isupper():
            goal = i
    if goal is None:
        goal = len(header) - 1
    cost = []
    for r in rows:
        try:
            cost.append(float(r[goal]))
        except (ValueError, IndexError):
            cost.append(None)
    valid = [i for i, c in enumerate(cost) if c is not None]
    if focus:
        exp = set(i for i in focus if i in valid)
    else:
        s = sorted(cost[i] for i in valid)
        thr = s[int(len(s) * 0.75)]
        exp = set(i for i in valid if cost[i] >= thr)
    n_all = len(valid)
    p = len(exp) / n_all if n_all else 0
    print("Rows: %d, expensive group: %d (%s)" % (
        n_all, len(exp), "given rows" if focus else "top 25%% by %s" % header[goal]))
    mean_all = sum(cost[i] for i in valid) / n_all
    print("Mean bill overall: %.4g" % mean_all)
    results = []
    for j, h in enumerate(header):
        if j == goal or h.endswith("X"):
            continue
        groups = {}
        for i in valid:
            v = rows[i][j]
            if v == "?":
                continue
            groups.setdefault(v, []).append(i)
        best = None
        for v, idx in groups.items():
            n = len(idx)
            if n < 3 or p <= 0 or p >= 1:
                continue
            k = sum(1 for i in idx if i in exp)
            z = (k - n * p) / math.sqrt(n * p * (1 - p))
            if k / n <= p:
                continue
            m = sum(cost[i] for i in idx) / n
            if best is None or z > best[0]:
                best = (z, v, n, k, m)
        if best:
            results.append((best[0], h, best))
    results.sort(key=lambda t: -t[0])
    factors = []
    for z, h, (zz, v, n, k, m) in results:
        if z < 2 and len(factors) >= 1:
            break
        if len(factors) >= 6:
            break
        print("%s = %s: %d/%d runs expensive (base %.0f%%), mean bill %.4g, z=%.1f"
              % (h, v, k, n, p * 100, m, z))
        factors.append({"column": h, "value": v})
    return factors


def main():
    header, rows = load(sys.argv[1])
    focus = []
    for a in sys.argv[2:]:
        try:
            focus.append(int(a))
        except ValueError:
            pass
    factors = analyze(header, rows, focus)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
