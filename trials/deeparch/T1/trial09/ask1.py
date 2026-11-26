import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def parse(header, rows):
    goal = None
    for i, h in enumerate(header):
        if h.strip() == "Aws-theano-":
            goal = i
    data = []
    for n, r in enumerate(rows):
        if goal >= len(r):
            continue
        v = r[goal].strip()
        if v == "?" or v == "":
            continue
        try:
            x = float(v)
        except ValueError:
            continue
        data.append((n, x))
    return data


def main():
    path = sys.argv[1]
    header, rows = load(path)
    data = parse(header, rows)
    data.sort(key=lambda t: t[1])
    vals = sorted(x for _, x in data)
    m = len(vals)
    if m:
        med = vals[m // 2]
        q1 = vals[m // 4]
        q3 = vals[(3 * m) // 4]
        print("Rows with a known bill: %d; median %.4g; Q1 %.4g; Q3 %.4g" % (m, med, q1, q3))
    print("Cheapest training configs (lowest Aws-theano- bill):")
    top = data[:5]
    for n, x in top:
        print("row %d: bill %.6g | %s" % (n, x, ",".join(rows[n])))
    print("RESULT " + json.dumps({"best": [n for n, _ in top]}))


if __name__ == "__main__":
    main()
