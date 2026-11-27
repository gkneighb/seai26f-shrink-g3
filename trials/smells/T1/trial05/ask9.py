import csv
import sys
import json
import math


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def pick_columns(header):
    cols = []
    for i, name in enumerate(header):
        if not name:
            continue
        if name.endswith("X"):
            continue
        if name.endswith("+") or name.endswith("-"):
            continue
        if name[0].isupper():
            cols.append(i)
    return cols


def to_float(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def scores(header, rows):
    cols = pick_columns(header)
    stats = {}
    for c in cols:
        vals = [to_float(r[c]) for r in rows if c < len(r)]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        med = median(vals)
        mad = median([abs(v - med) for v in vals])
        if mad == 0:
            sd = math.sqrt(sum((v - med) ** 2 for v in vals) / len(vals))
            scale = sd if sd > 0 else 1.0
        else:
            scale = mad * 1.4826
        stats[c] = (med, scale)
    result = []
    for idx, r in enumerate(rows):
        total = 0.0
        for c, (med, scale) in stats.items():
            v = to_float(r[c]) if c < len(r) else None
            if v is None:
                continue
            z = abs(v - med) / scale
            total += math.log1p(z) ** 2
        result.append((total, idx))
    return result


def main():
    if len(sys.argv) < 2:
        print("usage: script.py data.csv")
        return
    header, rows = load(sys.argv[1])
    sc = scores(header, rows)
    sc.sort(key=lambda t: (-t[0], t[1]))
    top = [i for _, i in sc[:5]]
    print("Methods that look least like the rest of the codebase")
    print("(robust per-column deviation from the median across all metrics):")
    for s, i in sc[:5]:
        print(f"  row {i}: strangeness score {s:.2f}")
    print("Check these rows for generated code or unusual structure.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
