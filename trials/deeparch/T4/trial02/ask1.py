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
    goal = header.index("Aws-theano-")
    vals = []
    for i, r in enumerate(rows):
        if len(r) <= goal:
            continue
        v = r[goal].strip()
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
    best = vals[:5]
    print("Cheapest past training configs (lowest training bill):")
    for x, i in best:
        print("row %d: bill %s" % (i, x))
    print("RESULT " + json.dumps({"best": [i for _, i in best]}))


if __name__ == "__main__":
    main()
