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
    # Goal column: Aws-theano- (symbol name, trailing '-' => minimise)
    # Ignore columns ending in upper-case X; '?' is missing.
    gi = header.index("Aws-theano-")
    data = []
    for i, r in enumerate(rows):
        if not r or len(r) <= gi:
            continue
        v = r[gi].strip()
        if v == "?" or v == "":
            continue
        try:
            val = float(v)
        except ValueError:
            continue
        data.append((i, val, r))
    return gi, data


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    gi, data = parse(header, rows)
    if len(sys.argv) > 2:
        want = set()
        for a in sys.argv[2:]:
            try:
                want.add(int(a))
            except ValueError:
                pass
        data = [d for d in data if d[0] in want]
    data.sort(key=lambda d: d[1])
    vals = sorted(d[1] for d in data)
    n = len(vals)
    if n == 0:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return
    med = vals[n // 2]
    q1 = vals[n // 4]
    print(f"{n} configs; median bill {med:.4g}, lower quartile {q1:.4g}")
    print("Cheapest configs (row: bill):")
    top = data[:5]
    for i, v, r in top:
        print(f"  row {i}: {v:.4g}  ({dict(zip(header[:gi], r[:gi]))})")
    print("RESULT " + json.dumps({"best": [d[0] for d in top]}))


if __name__ == "__main__":
    main()
