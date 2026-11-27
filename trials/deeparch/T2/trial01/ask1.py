import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal = header.index("Aws-theano-")
    vals = []
    for i, row in enumerate(rows):
        if len(row) <= goal:
            continue
        v = row[goal].strip()
        if v == "?" or v == "":
            continue
        try:
            x = float(v)
        except ValueError:
            continue
        if x != x:
            continue
        vals.append((x, i))
    vals.sort()
    n = len(vals)
    xs = [v for v, _ in vals]
    if n:
        med = xs[n // 2]
        q1 = xs[n // 4]
        q3 = xs[(3 * n) // 4]
        print("Rows with valid bill: %d" % n)
        print("Median bill: %g, Q1: %g, Q3: %g" % (med, q1, q3))
        print("Cheapest configs (lowest training bill):")
        for x, i in vals[:5]:
            print("row %d: bill %g | %s" % (i, x, ",".join(rows[i])))
    best = [i for _, i in vals[:5]]
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
