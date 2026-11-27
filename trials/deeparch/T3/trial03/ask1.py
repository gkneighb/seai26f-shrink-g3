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
    # goal column: Aws-theano- (lower is better); lower-case first letter -> symbol,
    # but the goal column is treated numerically for cost.
    gi = header.index("Aws-theano-")
    data = []
    for i, r in enumerate(rows):
        if len(r) <= gi:
            continue
        v = r[gi].strip()
        if v == "?" or v == "":
            continue
        try:
            c = float(v)
        except ValueError:
            continue
        if c != c:
            continue
        data.append((i, c))
    return data


def main():
    path = sys.argv[1]
    header, rows = load(path)
    data = parse(header, rows)
    data.sort(key=lambda t: t[1])
    costs = sorted(c for _, c in data)
    n = len(costs)
    if n == 0:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return
    med = costs[n // 2]
    q1 = costs[n // 4]
    q3 = costs[(3 * n) // 4]
    print("Rows with a bill: %d, median %.4g, Q1 %.4g, Q3 %.4g" % (n, med, q1, q3))
    top = data[:5]
    print("Cheapest configs (row, bill):")
    for i, c in top:
        print("  row %d: %.4g (%.1f%% of median)" % (i, c, 100.0 * c / med if med else 0))
        print("    " + ", ".join("%s=%s" % (h, v) for h, v in zip(header[:-1], rows[i][:-1])))
    print("RESULT " + json.dumps({"best": [i for i, _ in top]}))


if __name__ == "__main__":
    main()
