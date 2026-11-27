import csv
import json
import sys
import statistics


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def analyze(path, subset=None):
    header, rows = load(path)
    ti = header.index("Aws-theano-")
    items = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if len(r) <= ti:
            continue
        v = to_float(r[ti])
        if v is None:
            continue
        items.append((i, v, r))
    if not items:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return
    vals = sorted(v for _, v, _ in items)
    med = statistics.median(vals)
    q1 = vals[len(vals) // 4]
    mean = statistics.mean(vals)
    print(f"Rows with a bill: {len(items)}; median {med:.4g}, mean {mean:.4g}, 25th pct {q1:.4g}")
    items.sort(key=lambda t: (t[1], t[0]))
    best = items[:5]
    print("Cheapest training configs (lowest bill):")
    for i, v, r in best:
        cfg = ", ".join(f"{h}={x}" for h, x in zip(header, r) if h != "Aws-theano-")
        print(f"row {i}: bill={v:.4g} ({v / med:.2f}x median) | {cfg}")
    print("RESULT " + json.dumps({"best": [i for i, _, _ in best]}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(x) for x in sys.argv[2:])
        except ValueError:
            subset = None
    analyze(sys.argv[1], subset)


if __name__ == "__main__":
    main()
