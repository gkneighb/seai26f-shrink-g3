import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def analyze(path, subset=None):
    header, rows = load(path)
    goal = header.index("Aws-theano-")
    items = []
    for i, r in enumerate(rows):
        if len(r) <= goal:
            continue
        v = to_num(r[goal])
        if v is None:
            continue
        items.append((i, v))
    if subset:
        s = set(subset)
        items = [t for t in items if t[0] in s]
    items.sort(key=lambda t: t[1])
    vals = sorted(v for _, v in items)
    n = len(vals)
    if n:
        med = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
        q1 = vals[n // 4]
        q3 = vals[(3 * n) // 4]
    else:
        med = q1 = q3 = float("nan")
    print(f"Rows with a bill: {n}")
    print(f"Median bill: {med:.4g}, Q1: {q1:.4g}, Q3: {q3:.4g}")
    print("Cheapest configs (row: bill):")
    top = items[:5]
    for i, v in top:
        print(f"  row {i}: {v:.4g}")
        print("    " + ", ".join(f"{h}={rows[i][j]}" for j, h in enumerate(header) if j != goal))
    return [i for i, _ in top]


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = [int(x) for x in sys.argv[2:]]
    best = analyze(sys.argv[1], subset)
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
