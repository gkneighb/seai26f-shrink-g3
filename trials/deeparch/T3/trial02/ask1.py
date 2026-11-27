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
    goal = None
    for i, h in enumerate(header):
        if h.strip() == "Aws-theano-":
            goal = i
    vals = []
    for n, r in enumerate(rows):
        if not r or len(r) <= goal:
            continue
        v = r[goal].strip()
        if v == "?" or v == "":
            continue
        try:
            vals.append((float(v), n))
        except ValueError:
            continue
    vals.sort()
    best = [n for _, n in vals[:5]]
    print("Cheapest training configs (lowest Aws-theano- bill):")
    for v, n in vals[:5]:
        print("row %d: bill %.6g" % (n, v))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
