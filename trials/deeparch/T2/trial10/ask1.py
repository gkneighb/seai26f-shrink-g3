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


def parse_goal(header, rows):
    idx = header.index("Aws-theano-")
    out = []
    for i, r in enumerate(rows):
        if idx >= len(r):
            continue
        v = r[idx].strip()
        if v == "?" or v == "":
            continue
        try:
            x = float(v)
        except ValueError:
            continue
        if x != x:
            continue
        out.append((i, x))
    return out


def main():
    path = sys.argv[1]
    header, rows = load(path)
    vals = parse_goal(header, rows)
    vals.sort(key=lambda t: (t[1], t[0]))
    n = len(vals)
    print("Rows with a valid bill:", n)
    if n:
        xs = [v for _, v in vals]
        med = xs[n // 2]
        print("Median bill: %.4f, min: %.4f, max: %.4f" % (med, xs[0], xs[-1]))
    print("Cheapest training configs (row, bill):")
    for i, v in vals[:5]:
        print("  row %d: %.4f" % (i, v))
        print("    " + ", ".join("%s=%s" % (h, x) for h, x in zip(header, rows[i])))
    best = [i for i, _ in vals[:5]]
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
