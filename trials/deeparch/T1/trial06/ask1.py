import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        for r in reader:
            rows.append(r)
    return header, rows


def to_float(s):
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
    items = []
    for i, r in enumerate(rows):
        if len(r) <= goal:
            continue
        v = to_float(r[goal])
        if v is None:
            continue
        items.append((v, i))
    items.sort()
    vals = sorted(v for v, _ in items)
    n = len(vals)
    if n:
        q1 = vals[n // 4]
        med = vals[n // 2]
        print("Rows with a valid bill: %d" % n)
        print("Median bill: %.4f, lower quartile: %.4f" % (med, q1))
    top = items[:5]
    print("Cheapest past configs (row, bill):")
    for v, i in top:
        print("  row %d: %.4f" % (i, v))
        print("    " + ", ".join("%s=%s" % (h, x) for h, x in zip(header[:-1], rows[i][:-1])))
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main()
