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
    print("Cheapest training configs (lowest Aws-theano- bill):")
    for v, i in vals[:5]:
        cfg = dict(zip(header[:-1], rows[i][:-1]))
        print(f"row {i}: bill={v} config={cfg}")
    if vals:
        s = sorted(v for v, _ in vals)
        med = s[len(s) // 2]
        print(f"Median bill across {len(s)} rows: {med}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
