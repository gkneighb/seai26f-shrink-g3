import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def to_float(s):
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
        v = to_float(r[goal])
        if v is None:
            continue
        items.append((i, v, r))
    if subset:
        s = set(subset)
        items = [t for t in items if t[0] in s]
    items.sort(key=lambda t: t[1])
    vals = sorted(t[1] for t in items)
    n = len(vals)
    if n:
        median = vals[n // 2]
        q1 = vals[n // 4]
    else:
        median = q1 = 0
    print("Unusually cheap training configs (lowest Aws-theano- bill):")
    print(f"rows with valid bill: {n}, median bill: {median:.4g}, Q1: {q1:.4g}")
    for i, v, r in items[:5]:
        print(f"row {i}: bill={v:.4g}  " + ",".join(r[:goal]))
    best = [t[0] for t in items[:5]]
    print("RESULT " + json.dumps({"best": best}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = [int(x) for x in sys.argv[2:]]
        except ValueError:
            subset = None
    analyze(sys.argv[1], subset)


if __name__ == "__main__":
    main()
