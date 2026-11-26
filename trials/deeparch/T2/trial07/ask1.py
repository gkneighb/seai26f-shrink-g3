import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if v != v:
        return None
    return v


def analyze(path, selected=None):
    header, rows = load(path)
    goal_idx = header.index("Aws-theano-")
    entries = []
    for i, r in enumerate(rows):
        if len(r) <= goal_idx:
            continue
        v = to_num(r[goal_idx])
        if v is None:
            continue
        entries.append((v, i))
    entries.sort()
    vals = [v for v, _ in entries]
    n = len(vals)
    if n:
        med = vals[n // 2]
        q1 = vals[n // 4]
        q3 = vals[(3 * n) // 4]
    else:
        med = q1 = q3 = float("nan")
    print(f"Rows: {len(rows)}, with valid bill: {n}")
    print(f"Bill (lower is better): min={vals[0] if n else 'NA'}, "
          f"Q1={q1}, median={med}, Q3={q3}")
    top = entries[:5]
    print("Cheapest training configs (row: bill):")
    for v, i in top:
        print(f"  row {i}: {v}")
        print("    " + ", ".join(f"{h}={x}" for h, x in zip(header[:-1], rows[i][:-1])))
    return [i for _, i in top]


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    best = analyze(sys.argv[1])
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
