import csv
import json
import sys
import statistics


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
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


def analyze(path, subset=None):
    header, rows = load(path)
    gname = "Aws-theano-"
    gi = header.index(gname) if gname in header else len(header) - 1
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    vals = []
    for n, r in enumerate(rows):
        if len(r) <= gi:
            continue
        v = to_num(r[gi])
        if v is None:
            continue
        if subset is not None and n not in subset:
            continue
        vals.append((v, n))
    if not vals:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return
    costs = [v for v, _ in vals]
    med = statistics.median(costs)
    q = statistics.quantiles(costs, n=4) if len(costs) >= 2 else [costs[0]] * 3
    q1, q3 = q[0], q[2]
    iqr = q3 - q1
    fence = q1 - 1.5 * iqr
    vals.sort(key=lambda t: (t[0], t[1]))
    best = vals[:5]
    print(f"Rows with a bill: {len(vals)}; median {med:.4g}, "
          f"Q1 {q1:.4g}, Q3 {q3:.4g}, min {costs and min(costs):.4g}, max {max(costs):.4g}")
    print(f"Statistical low-outlier fence (Q1-1.5*IQR): {fence:.4g}")
    print("The 5 cheapest past training configs:")
    for v, n in best:
        cfg = ", ".join(f"{header[i]}={rows[n][i]}" for i in range(len(header))
                        if i != gi and i not in ignore and i < len(rows[n]))
        flag = " (unusually cheap)" if v < fence else ""
        print(f"  row {n}: bill {v:.4g} ({v / med:.2f}x median){flag}\n    {cfg}")
    print("RESULT " + json.dumps({"best": [n for _, n in best]}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    analyze(sys.argv[1], subset)


if __name__ == "__main__":
    main()
