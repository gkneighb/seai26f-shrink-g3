import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def main():
    path = sys.argv[1]
    header, rows = load(path)
    idx = header.index("Aws-theano-")
    vals = []
    for i, r in enumerate(rows):
        if len(r) <= idx:
            continue
        v = r[idx].strip()
        if v == "?" or v == "":
            continue
        try:
            vals.append((float(v), i))
        except ValueError:
            continue
    vals.sort()
    n = len(vals)
    if n == 0:
        print("No valid rows.")
        print('RESULT {"best": []}')
        return
    costs = sorted(v for v, _ in vals)
    median = costs[n // 2]
    q1 = costs[n // 4]
    q3 = costs[(3 * n) // 4]
    print(f"Rows with a bill: {n}")
    print(f"Median bill: {median:.4g}, Q1: {q1:.4g}, Q3: {q3:.4g}, min: {costs[0]:.4g}")
    top = vals[:5]
    print("Cheapest configs (lowest training bill):")
    for v, i in top:
        print(f"  row {i}: bill {v:.4g}")
        print("    " + ", ".join(f"{h}={x}" for h, x in zip(header[:-1], rows[i][:-1])))
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main()
