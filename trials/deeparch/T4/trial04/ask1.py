import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def parse(header, rows):
    # goal column: Aws-theano- (lower is better); numeric as first letter upper case
    goal_idx = header.index("Aws-theano-")
    data = []
    for i, r in enumerate(rows):
        if not r or all(c.strip() == "" for c in r):
            continue
        v = r[goal_idx].strip() if goal_idx < len(r) else "?"
        if v == "?" or v == "":
            continue
        try:
            x = float(v)
        except ValueError:
            continue
        data.append((i, x))
    return data


def main(path, subset=None):
    header, rows = load(path)
    data = parse(header, rows)
    if subset:
        s = set(subset)
        data = [d for d in data if d[0] in s]
    data.sort(key=lambda d: d[1])
    vals = sorted(x for _, x in data)
    n = len(vals)
    if n == 0:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return
    med = vals[n // 2]
    q1 = vals[n // 4]
    q3 = vals[(3 * n) // 4]
    print(f"{n} configs with a bill; median {med:.4g}, Q1 {q1:.4g}, Q3 {q3:.4g}")
    print("Cheapest configs (row, bill):")
    top = data[:5]
    for i, x in top:
        print(f"  row {i}: {x:.4g}")
    print("RESULT " + json.dumps({"best": [i for i, _ in top]}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    sub = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(sys.argv[1], sub)
