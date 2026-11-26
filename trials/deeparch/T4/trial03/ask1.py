import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def find_goal(header):
    for i, h in enumerate(header):
        if h.endswith("-") and h[:1].isupper():
            return i
    return len(header) - 1


def parse(rows, gi):
    vals = []
    for idx, r in enumerate(rows):
        if gi >= len(r):
            continue
        s = r[gi].strip()
        if s == "?" or s == "":
            continue
        try:
            v = float(s)
        except ValueError:
            continue
        if v != v:
            continue
        vals.append((idx, v))
    return vals


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi = find_goal(header)
    vals = parse(rows, gi)
    vals.sort(key=lambda t: t[1])
    n = len(vals)
    vs = [v for _, v in vals]
    median = vs[n // 2] if n else float("nan")
    print(f"Goal column: {header[gi]} (lower is better); {n} rows with valid values")
    print(f"Median bill: {median:.4f}; min: {vs[0]:.4f}; max: {vs[-1]:.4f}")
    top = vals[:5]
    print("Cheapest configs (row number: bill):")
    for idx, v in top:
        print(f"  row {idx}: {v:.4f}")
        print("    " + ", ".join(f"{h}={x}" for h, x in zip(header[:gi], rows[idx][:gi])))
    print("RESULT " + json.dumps({"best": [i for i, _ in top]}))


if __name__ == "__main__":
    main()
