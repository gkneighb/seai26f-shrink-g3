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
    gi = header.index("Aws-theano-")
    vals = []
    for i, r in enumerate(rows):
        if len(r) <= gi:
            continue
        v = r[gi].strip()
        if v == "?" or v == "":
            continue
        try:
            vals.append((float(v), i))
        except ValueError:
            continue
    vals.sort()
    best = [i for _, i in vals[:5]]
    print("Cheapest past training configs (lowest Aws-theano- bill):")
    for c, i in vals[:5]:
        print(f"row {i}: bill {c}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
