import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def roles(header):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            feats.append(i)
    return goals, feats


def goal_score(row, header, goals):
    s = 0.0
    for i in goals:
        v = num(row[i])
        if v is None:
            continue
        s += v if header[i].endswith("+") else -v
    return s


def column_std(rows, i):
    vals = [num(r[i]) for r in rows if i < len(r)]
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def analyse(path, a, b):
    header, rows = load(path)
    goals, feats = roles(header)
    ra, rb = rows[a], rows[b]
    sa = goal_score(ra, header, goals)
    sb = goal_score(rb, header, goals)
    better = "a" if sa >= sb else "b"

    diffs = []
    for i in feats:
        va, vb = num(ra[i]), num(rb[i])
        if va is None or vb is None or va == vb:
            continue
        sd = column_std(rows, i)
        d = abs(va - vb) / sd if sd > 0 else 0.0
        diffs.append((d, i))
    diffs.sort(key=lambda t: -t[0])
    top = diffs[:5]

    print(f"Row a = {a}, row b = {b}")
    for i in goals:
        print(f"  {header[i]}: a={ra[i]} b={rb[i]}")
    print(f"Goal score (higher is better): a={sa}, b={sb}")
    print(f"Row {better} ({a if better == 'a' else b}) is the more smelly one "
          f"(flagged more strongly).")
    print("Main differences the author can act on (largest standardized gaps):")
    reasons = []
    for d, i in top:
        print(f"  {header[i]}: a={ra[i]} b={rb[i]} (gap {d:.2f} std devs)")
        reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})
    print("Reduce size, complexity, nesting and foreign-data access in the "
          "flagged method to remove the smell.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        print('RESULT {"better": "a", "reasons": []}')
        return
    analyse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
