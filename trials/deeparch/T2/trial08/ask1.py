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


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal = header.index("Aws-theano-")
    vals = []
    for i, r in enumerate(rows):
        if len(r) <= goal:
            continue
        v = to_num(r[goal])
        if v is not None:
            vals.append((v, i))
    vals.sort()
    n = len(vals)
    sv = [v for v, _ in vals]
    median = sv[n // 2] if n else float("nan")
    q1 = sv[n // 4] if n else float("nan")
    print(f"{n} rows with a bill; median={median:.4g}, Q1={q1:.4g}, min={sv[0]:.4g}")
    print("Cheapest configs (lowest training bill):")
    top = vals[:5]
    for v, i in top:
        print(f"  row {i}: bill={v:.4g}  {dict(zip(header[:-1], rows[i][:-1]))}")
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main()
