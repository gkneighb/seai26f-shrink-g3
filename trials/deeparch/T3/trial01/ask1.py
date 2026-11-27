import sys
import csv
import json
import statistics


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(x) for x in sys.argv[2:])
        except ValueError:
            subset = None
    header, rows = load(path)
    gi = header.index("Aws-theano-")
    items = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if gi >= len(r):
            continue
        v = r[gi].strip()
        if v == "?" or v == "":
            continue
        try:
            items.append((float(v), i))
        except ValueError:
            continue
    items.sort()
    vals = [v for v, _ in items]
    if not vals:
        print("No usable rows.")
        print("RESULT " + json.dumps({"best": []}))
        return
    med = statistics.median(vals)
    q = statistics.quantiles(vals, n=4) if len(vals) >= 2 else [vals[0]] * 3
    iqr = q[2] - q[0]
    thr = q[0] - 1.5 * iqr
    print(f"{len(vals)} configs with a bill; median {med:.4g}, "
          f"Q1 {q[0]:.4g}, Q3 {q[2]:.4g}, min {vals[0]:.4g}")
    n_out = sum(1 for v in vals if v < thr)
    print(f"Configs below the outlier fence ({thr:.4g}): {n_out}")
    print("Cheapest 5 configs (row, bill):")
    top = items[:5]
    for v, i in top:
        print(f"  row {i}: bill {v:.4g}  | " +
              ", ".join(f"{h}={rows[i][k]}" for k, h in enumerate(header) if k != gi))
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main()
