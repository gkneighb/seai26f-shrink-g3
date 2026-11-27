import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        for r in reader:
            rows.append(r)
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
    goal_idx = header.index("Aws-theano-")
    vals = []
    for i, r in enumerate(rows):
        if goal_idx < len(r):
            v = to_num(r[goal_idx])
            if v is not None:
                vals.append((v, i))
    vals.sort()
    n = len(vals)
    print(f"Rows with a valid bill: {n}")
    if n:
        bills = [v for v, _ in vals]
        median = bills[n // 2]
        print(f"Median bill: {median:.4f}; min: {bills[0]:.4f}; max: {bills[-1]:.4f}")
    print("Cheapest configurations (lowest training bill):")
    top = vals[:5]
    for v, i in top:
        r = rows[i]
        desc = ", ".join(f"{h}={x}" for h, x in zip(header[:-1], r[:-1]))
        print(f"row {i}: bill={v:.4f} | {desc}")
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main()
