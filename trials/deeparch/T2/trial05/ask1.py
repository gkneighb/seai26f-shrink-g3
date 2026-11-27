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
        return float(s)
    except ValueError:
        return None


def analyse(path, subset=None):
    header, rows = load(path)
    goal_idx = header.index("Aws-theano-")
    entries = []
    for i, r in enumerate(rows):
        if len(r) <= goal_idx:
            continue
        v = to_num(r[goal_idx])
        if v is None:
            continue
        entries.append((i, v))
    if subset is not None:
        keep = set(subset)
        entries = [e for e in entries if e[0] in keep]
    entries.sort(key=lambda e: e[1])
    vals = sorted(v for _, v in entries)
    n = len(vals)
    if n:
        median = vals[n // 2]
        q1 = vals[n // 4]
    else:
        median = q1 = float("nan")
    best = entries[:5]
    print("Rows considered:", n)
    print("Median bill: %.4f, lower quartile: %.4f" % (median, q1))
    print("Cheapest configs (row, bill):")
    for i, v in best:
        cfg = dict(zip(header, rows[i]))
        print(" row %d bill %.4f %s" % (
            i, v, {k: cfg[k] for k in header[:-1]}))
    return [i for i, _ in best]


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = []
        for a in sys.argv[2:]:
            for p in a.split(","):
                p = p.strip()
                if p:
                    subset.append(int(p))
    best = analyse(sys.argv[1], subset)
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
