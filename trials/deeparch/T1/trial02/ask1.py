import csv
import json
import sys
import statistics


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r]
    return header, rows


def parse_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def analyse(header, rows, subset=None):
    gi = header.index("Aws-theano-")
    items = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if gi >= len(r):
            continue
        v = parse_num(r[gi])
        if v is None:
            continue
        items.append((v, i))
    items.sort()
    return gi, items


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for part in a.replace(",", " ").split():
                try:
                    subset.add(int(part))
                except ValueError:
                    pass
    gi, items = analyse(header, rows, subset)
    if not items:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return
    vals = [v for v, _ in items]
    med = statistics.median(vals)
    q = statistics.quantiles(vals, n=4) if len(vals) >= 2 else [vals[0]] * 3
    q1, q3 = q[0], q[2]
    iqr = q3 - q1
    thr = q1 - 1.5 * iqr
    cheap = [(v, i) for v, i in items if v < thr]
    print(f"Rows with a bill: {len(vals)}; min {vals[0]:.4g}, median {med:.4g}, max {vals[-1]:.4g}")
    print(f"Q1 {q1:.4g}, Q3 {q3:.4g}; statistical-outlier cheapness threshold {thr:.4g}")
    print(f"Configs unusually cheap by the outlier rule: {len(cheap)}")
    print("Cheapest 5 configs (lowest training bill):")
    top = items[:5]
    for v, i in top:
        cfg = ", ".join(f"{header[j]}={rows[i][j]}" for j in range(len(header)) if j != gi and j < len(rows[i]))
        print(f"  row {i}: bill={v:.4g} ({v / med:.2f}x median) | {cfg}")
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main()
