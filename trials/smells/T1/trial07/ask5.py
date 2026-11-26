import csv
import json
import sys


def load(path, rows=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        data = [row for row in r if row]
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def best_range(pairs, P, N):
    # pairs: list of (x, y) y in {0,1}; returns (J, lo, hi)
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0])
    for x, y in pairs:
        agg[x][y] += 1
    xs = sorted(agg)
    if len(xs) < 2 or P == 0 or N == 0:
        return None
    best = None
    c0 = c1 = 0
    for x in xs:  # x <= t
        c0 += agg[x][0]
        c1 += agg[x][1]
        j = c1 / P - c0 / N
        if x != xs[-1] and (best is None or j > best[0]):
            best = (j, xs[0], x)
    c0 = c1 = 0
    for x in reversed(xs):  # x >= t
        c0 += agg[x][0]
        c1 += agg[x][1]
        j = c1 / P - c0 / N
        if x != xs[0] and (best is None or j > best[0]):
            best = (j, x, xs[-1])
    for x in xs:  # single value
        j = agg[x][1] / P - agg[x][0] / N
        if best is None or j > best[0] + 1e-12:
            best = (j, x, x)
    return best


def fmt(v):
    return int(v) if float(v).is_integer() else round(v, 4)


def analyze(path, rows=None):
    header, data = load(path, rows)
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    gi = [idx[g] for g in goals]
    ignore = {h for h in header if h.endswith("X")}
    labels = []
    for row in data:
        labels.append(1 if any(num(row[i]) == 1 for i in gi if i < len(row)) else 0)
    P = sum(labels)
    N = len(labels) - P
    print(f"Rows: {len(data)}; smelly (any of {', '.join(goals)}): {P}; clean: {N}")
    for g, i in zip(goals, gi):
        c = sum(1 for row in data if num(row[i]) == 1)
        print(f"  {g}: {c} smelly")
    results = []
    for h in header:
        if h in goals or h in ignore or not h[0].isupper():
            continue
        i = idx[h]
        pairs = []
        for row, y in zip(data, labels):
            v = num(row[i]) if i < len(row) else None
            if v is not None:
                pairs.append((v, y))
        p = sum(y for _, y in pairs)
        n = len(pairs) - p
        b = best_range(pairs, p, n)
        if b and b[0] > 0:
            j, lo, hi = b
            inn = [y for x, y in pairs if lo <= x <= hi]
            prec = sum(inn) / len(inn) if inn else 0
            results.append((j, h, lo, hi, prec, sum(inn) / p if p else 0))
    results.sort(reverse=True)
    print("\nMetrics that best separate smelly from clean methods:")
    print("(score = recall - false positive rate within the range)")
    for j, h, lo, hi, prec, rec in results[:10]:
        print(f"  {h} in [{fmt(lo)}, {fmt(hi)}]: score {j:.3f}, "
              f"{prec:.0%} of methods in range are smelly, covers {rec:.0%} of smelly")
    factors = []
    for j, h, lo, hi, prec, rec in results[:6]:
        if lo == hi:
            factors.append({"column": h, "value": fmt(lo)})
        else:
            factors.append({"column": h, "lo": fmt(lo), "hi": fmt(hi)})
    print("RESULT " + json.dumps({"factors": factors}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    rows = [int(a) for a in sys.argv[2:]] or None
    analyze(sys.argv[1], rows)


if __name__ == "__main__":
    main()
